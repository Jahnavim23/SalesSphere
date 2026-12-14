"""Comprehensive automated test suite for SalesSphere."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from analytics import (
    SEGMENT_ORDER,
    clean_and_preprocess,
    compute_rfm_segmentation,
    generate_recommendations,
    load_raw_dataset,
)
from api import create_app
from database import DatabaseManager
from forecasting import (
    FEATURE_COLUMNS,
    ForecasterService,
    build_weekly_series_for_products,
    chronological_split,
    create_lag_features,
    train_and_evaluate_models,
)
from storage import StorageError, StorageManager


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Create a small deterministic fixture spanning 30 weeks for fast testing."""
    rows = []
    start = pd.Timestamp("2025-01-06")
    skus = [("SKU1", "Mug", 10.0), ("SKU2", "Lamp", 25.0), ("SKU3", "Candle", 15.0)]
    customers = ["C001", "C002", "C003", "C004", "C005", "C006"]
    countries = ["United Kingdom", "Germany", "France"]
    inv = 1000
    for w in range(30):
        dt = (start + pd.Timedelta(weeks=w)).strftime("%Y-%m-%d 10:00:00")
        for idx, (sku, desc, price) in enumerate(skus):
            inv += 1
            cust = customers[(w + idx) % len(customers)]
            ctry = countries[(w + idx) % len(countries)]
            rows.append(
                {
                    "InvoiceNo": str(inv),
                    "StockCode": sku,
                    "Description": desc,
                    "Quantity": 3 + ((w + idx) % 5),
                    "InvoiceDate": dt,
                    "UnitPrice": price,
                    "CustomerID": cust,
                    "Country": ctry,
                }
            )
    # Add dirty rows for cleaning assertions
    rows.append(
        {
            "InvoiceNo": "9991",
            "StockCode": "SKU1",
            "Description": "Mug",
            "Quantity": -2,
            "InvoiceDate": "2025-02-01 10:00:00",
            "UnitPrice": 10.0,
            "CustomerID": "C001",
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "InvoiceNo": "C9992",
            "StockCode": "SKU1",
            "Description": "Mug",
            "Quantity": 2,
            "InvoiceDate": "2025-02-01 10:00:00",
            "UnitPrice": 10.0,
            "CustomerID": "C001",
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "InvoiceNo": "9993",
            "StockCode": "SKU1",
            "Description": "Mug",
            "Quantity": 2,
            "InvoiceDate": "2025-02-01 10:00:00",
            "UnitPrice": 0.0,
            "CustomerID": "C001",
            "Country": "United Kingdom",
        }
    )
    rows.append(
        {
            "InvoiceNo": "9994",
            "StockCode": "SKU1",
            "Description": "Mug",
            "Quantity": 2,
            "InvoiceDate": "2025-02-01 10:00:00",
            "UnitPrice": 10.0,
            "CustomerID": None,
            "Country": "United Kingdom",
        }
    )
    # Exact duplicate of first row
    rows.append(dict(rows[0]))
    return pd.DataFrame(rows)


def test_dataset_validation_and_xlsx_csv_ingestion(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    csv_path = tmp_path / "sample.csv"
    xlsx_path = tmp_path / "sample.xlsx"
    sample_raw_df.to_csv(csv_path, index=False)
    sample_raw_df.to_excel(xlsx_path, index=False)

    assert len(load_raw_dataset(csv_path)) == len(sample_raw_df)
    assert len(load_raw_dataset(xlsx_path)) == len(sample_raw_df)

    bad_path = tmp_path / "bad.csv"
    sample_raw_df.drop(columns=["UnitPrice"]).to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw_dataset(bad_path)


def test_data_cleaning_and_revenue_calculation(sample_raw_df: pd.DataFrame) -> None:
    cleaned, stats = clean_and_preprocess(sample_raw_df, dataset_source="Test Fixture", is_synthetic=True)
    assert stats["original_records"] == len(sample_raw_df)
    assert stats["cleaned_records"] == 90
    assert stats["removed_records"] == 5
    assert (cleaned["Quantity"] > 0).all()
    assert (cleaned["UnitPrice"] > 0).all()
    expected_rev = (cleaned["Quantity"] * cleaned["UnitPrice"]).round(2)
    pd.testing.assert_series_equal(cleaned["TotalRevenue"], expected_rev, check_names=False)


def test_database_initialization_and_duplicate_prevention(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db_path = tmp_path / "test.db"
    db = DatabaseManager(db_path)
    cleaned, _ = clean_and_preprocess(sample_raw_df)

    first = db.insert_transactions_batch(cleaned)
    assert first["inserted_transactions"] == 90
    assert first["skipped_duplicates"] == 0

    second = db.insert_transactions_batch(cleaned)
    assert second["inserted_transactions"] == 0
    assert second["skipped_duplicates"] == 90

    with sqlite3.connect(db_path) as conn:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        indexes = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
    assert {"Products", "Customers", "Transactions"}.issubset(tables)
    assert {
        "idx_transactions_invoice_date",
        "idx_transactions_stock_code",
        "idx_transactions_customer_id",
        "idx_transactions_country",
    }.issubset(indexes)


def test_empty_database_summary_handles_zero_division(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "empty.db")
    db.initialize_schema()
    kpis = db.get_summary_kpis()
    assert kpis["total_revenue"] == 0.0
    assert kpis["average_order_value"] == 0.0
    assert kpis["repeat_purchase_rate"] == 0.0
    assert kpis["monthly_revenue_growth"] == 0.0


def test_customer_segmentation_and_recommendations(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db = DatabaseManager(tmp_path / "rfm.db")
    cleaned, _ = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)

    rfm_base = db.get_customer_rfm_base()
    seg = compute_rfm_segmentation(rfm_base)
    assert seg["total_customers"] == 6
    assert [s["segment"] for s in seg["segment_summary"]] == SEGMENT_ORDER
    assert sum(s["customer_count"] for s in seg["segment_summary"]) == 6

    recs = generate_recommendations(db, seg["segment_summary"])
    assert len(recs) >= 1
    assert all("recommendation" in r and "category" in r for r in recs)


def test_forecast_feature_generation_and_leakage_prevention(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db = DatabaseManager(tmp_path / "fc.db")
    cleaned, _ = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)

    weekly_raw = db.get_weekly_product_demand()
    weekly_series = build_weekly_series_for_products(weekly_raw, stock_codes=["SKU1"])
    feat_orig = create_lag_features(weekly_series)

    assert set(FEATURE_COLUMNS).issubset(feat_orig.columns)
    assert not feat_orig[FEATURE_COLUMNS].isna().any().any()

    # Mutate future weeks and verify earlier features remain identical (no target leakage)
    perturbed = weekly_series.copy()
    cutoff_idx = len(perturbed) - 4
    perturbed.loc[cutoff_idx:, "units_sold"] = 9999.0
    feat_perturbed = create_lag_features(perturbed)

    early_orig = feat_orig.iloc[: len(feat_orig) - 4][FEATURE_COLUMNS].reset_index(drop=True)
    early_pert = feat_perturbed.iloc[: len(feat_perturbed) - 4][FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(early_orig, early_pert)

    train_df, val_df, test_df = chronological_split(feat_orig)
    assert train_df["week_start"].max() < val_df["week_start"].min()
    assert val_df["week_start"].max() < test_df["week_start"].min()


def test_model_training_artifact_loading_and_nonnegative_predictions(
    tmp_path: Path, sample_raw_df: pd.DataFrame
) -> None:
    db = DatabaseManager(tmp_path / "ml.db")
    art_dir = tmp_path / "artifacts"
    cleaned, stats = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)

    report = train_and_evaluate_models(
        db=db,
        artifacts_dir=art_dir,
        dataset_fingerprint=stats["dataset_fingerprint"],
        force_retrain=True,
    )
    assert report["selected_model"] in {
        "Naive Last-Week Baseline",
        "Ridge Regression",
        "HistGradientBoostingRegressor",
    }
    assert (art_dir / "forecast_models.joblib").exists()
    assert (art_dir / "model_metrics.json").exists()

    service = ForecasterService(art_dir)
    service.load()
    assert service.is_loaded

    for horizon in (1, 2, 4):
        pred = service.predict("SKU1", horizon=horizon)
        assert len(pred["forecast"]) == horizon
        assert all(item["predicted_units"] >= 0.0 for item in pred["forecast"])


def test_api_endpoints_and_invalid_forecast_requests(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db_path = tmp_path / "api.db"
    art_dir = tmp_path / "artifacts"
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    db = DatabaseManager(db_path)
    cleaned, stats = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)
    (art_dir).mkdir(parents=True, exist_ok=True)
    (art_dir / "dataset_metadata.json").write_text(json.dumps(stats), encoding="utf-8")
    train_and_evaluate_models(db=db, artifacts_dir=art_dir, dataset_fingerprint=stats["dataset_fingerprint"])

    app = create_app(db_path=db_path, artifacts_dir=art_dir, data_dir=data_dir)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["models_loaded"] is True

        for ep in [
            "/analytics/summary",
            "/analytics/trends?freq=monthly",
            "/analytics/products?limit=5",
            "/customers/segments",
            "/products",
            "/forecast?product_id=SKU1&horizon=4",
            "/models/metrics",
            "/recommendations",
        ]:
            res = client.get(ep)
            assert res.status_code == 200, f"Failed {ep}: {res.text}"

        # Invalid forecast requests
        assert client.get("/forecast").status_code == 422
        assert client.get("/forecast?product_id=SKU1&horizon=3").status_code == 422
        assert client.get("/forecast?product_id=UNKNOWN_SKU&horizon=4").status_code == 404


def test_mocked_s3_storage_operations_and_error_handling(tmp_path: Path) -> None:
    mock_s3 = MagicMock()
    storage = StorageManager(
        backend="s3",
        aws_region="ap-south-1",
        bucket_name="salessphere-test-bucket",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        s3_client=mock_s3,
    )

    sample_file = tmp_path / "sample.csv"
    sample_file.write_text("a,b\n1,2\n", encoding="utf-8")

    up_ds = storage.upload_dataset(sample_file)
    assert up_ds["location"] == "s3://salessphere-test-bucket/datasets/sample.csv"
    mock_s3.upload_file.assert_called_once()

    up_art = storage.upload_artifact(sample_file, remote_key="artifacts/model.joblib")
    assert up_art["location"] == "s3://salessphere-test-bucket/artifacts/model.joblib"

    rep = storage.save_evaluation_report({"mae": 1.23}, filename="metrics.json")
    assert rep["backend"] == "s3"
    mock_s3.put_object.assert_called_once()

    status = storage.get_status()
    assert status["s3_connected"] is True

    # Simulate S3 permission failure
    mock_s3.upload_file.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Access Denied"}}, "PutObject"
    )
    with pytest.raises(StorageError, match="Failed to upload dataset to S3"):
        storage.upload_dataset(sample_file)


def test_local_storage_mode_works_without_aws_credentials(tmp_path: Path) -> None:
    storage = StorageManager(
        backend="local",
        bucket_name="",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    src = tmp_path / "raw.csv"
    src.write_text("col\n1\n", encoding="utf-8")
    res = storage.upload_dataset(src)
    assert res["backend"] == "local"
    assert Path(res["location"]).exists()
    status = storage.get_status()
    assert status["backend"] == "local"
    assert status["s3_connected"] is False


def test_sql_country_and_top_products_aggregation(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db = DatabaseManager(tmp_path / "agg.db")
    cleaned, _ = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)

    countries = db.get_revenue_by_country()
    assert len(countries) == 3
    assert sum(c["orders"] for c in countries) == 90

    top_rev = db.get_top_products(limit=2, sort_by="revenue")
    assert len(top_rev) == 2
    assert top_rev[0]["revenue"] >= top_rev[1]["revenue"]


def test_model_reuse_when_dataset_fingerprint_unchanged(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    db = DatabaseManager(tmp_path / "reuse.db")
    art_dir = tmp_path / "artifacts"
    cleaned, stats = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)

    first = train_and_evaluate_models(
        db=db, artifacts_dir=art_dir, dataset_fingerprint=stats["dataset_fingerprint"], force_retrain=True
    )
    mtime_before = (art_dir / "forecast_models.joblib").stat().st_mtime_ns
    second = train_and_evaluate_models(
        db=db, artifacts_dir=art_dir, dataset_fingerprint=stats["dataset_fingerprint"], force_retrain=False
    )
    mtime_after = (art_dir / "forecast_models.joblib").stat().st_mtime_ns
    assert mtime_before == mtime_after
    assert first["selected_model"] == second["selected_model"]


def test_model_loading_recovery_on_incompatible_pickle(
    tmp_path: Path, sample_raw_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = DatabaseManager(tmp_path / "recover.db")
    art_dir = tmp_path / "artifacts"
    cleaned, stats = clean_and_preprocess(sample_raw_df)
    db.insert_transactions_batch(cleaned)

    train_and_evaluate_models(
        db=db, artifacts_dir=art_dir, dataset_fingerprint=stats["dataset_fingerprint"], force_retrain=True
    )

    import joblib

    real_load = joblib.load
    calls = {"n": 0}

    def flaky_load(path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise AttributeError("Can't get attribute 'SimulatedMissingClass' on <module 'sklearn'>")
        return real_load(path)

    monkeypatch.setattr(joblib, "load", flaky_load)

    service = ForecasterService(art_dir)
    recovered = service.load_or_recover(db=db, dataset_fingerprint=stats["dataset_fingerprint"])
    assert recovered is True
    assert service.is_loaded is True
    assert service.predict("SKU1", horizon=2)["total_predicted_units"] >= 0.0


