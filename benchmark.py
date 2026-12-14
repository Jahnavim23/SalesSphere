"""Performance benchmarking script for SalesSphere."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient

from analytics import clean_and_preprocess, load_raw_dataset, resolve_dataset_source
from api import create_app
from database import DatabaseManager
from forecasting import ForecasterService, train_and_evaluate_models


def run_benchmark(
    data_dir: str | Path = "data",
    artifacts_dir: str | Path = "artifacts",
    db_path: str | Path = "data/salessphere.db",
) -> Dict[str, Any]:
    d_dir = Path(data_dir)
    a_dir = Path(artifacts_dir)

    raw_path, source_name, is_synthetic, currency = resolve_dataset_source(d_dir)
    raw_df = load_raw_dataset(raw_path)

    t_prep0 = time.perf_counter()
    cleaned_df, prep_stats = clean_and_preprocess(
        raw_df, dataset_source=source_name, is_synthetic=is_synthetic, currency=currency
    )
    prep_ms = round((time.perf_counter() - t_prep0) * 1000.0, 2)

    db = DatabaseManager(db_path)
    db.initialize_schema()
    db.insert_transactions_batch(cleaned_df)

    t_train0 = time.perf_counter()
    metrics_report = train_and_evaluate_models(
        db=db,
        artifacts_dir=a_dir,
        dataset_fingerprint=prep_stats["dataset_fingerprint"],
        force_retrain=True,
    )
    train_sec = round(time.perf_counter() - t_train0, 4)

    forecaster = ForecasterService(a_dir)
    forecaster.load()
    sample_sku = forecaster.get_supported_products()[0]["stock_code"]

    t_pred0 = time.perf_counter()
    fc_res = forecaster.predict(sample_sku, horizon=4)
    pred_ms = round((time.perf_counter() - t_pred0) * 1000.0, 3)

    app = create_app(db_path=db_path, artifacts_dir=a_dir, data_dir=d_dir)
    api_timings_ms: Dict[str, float] = {}
    with TestClient(app) as client:
        endpoints = [
            "/health",
            "/analytics/summary",
            "/analytics/trends?freq=monthly",
            "/analytics/products?limit=10",
            "/customers/segments",
            "/products",
            f"/forecast?product_id={sample_sku}&horizon=4",
            "/models/metrics",
            "/recommendations",
        ]
        # Warm-up pass + measured pass
        for ep in endpoints:
            client.get(ep)
        for ep in endpoints:
            t0 = time.perf_counter()
            r = client.get(ep)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            assert r.status_code == 200, f"Endpoint {ep} failed with {r.status_code}"
            api_timings_ms[ep] = elapsed

    results = {
        "dataset_source": source_name,
        "original_records": prep_stats["original_records"],
        "cleaned_records": prep_stats["cleaned_records"],
        "preprocessing_time_ms": prep_ms,
        "model_training_duration_sec": train_sec,
        "selected_model": metrics_report["selected_model"],
        "selected_model_metrics": metrics_report["selected_model_metrics"],
        "single_forecast_latency_ms": pred_ms,
        "api_warm_response_times_ms": api_timings_ms,
        "max_warm_api_response_ms": max(api_timings_ms.values()),
        "avg_warm_api_response_ms": round(sum(api_timings_ms.values()) / len(api_timings_ms), 2),
        "sample_forecast_total_units": fc_res["total_predicted_units"],
    }

    out_path = a_dir / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    bench = run_benchmark()
    print(json.dumps(bench, indent=2))
