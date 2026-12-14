"""Automated AWS S3 simulation tests using Moto (no live AWS calls or charges)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from moto import mock_aws
from sklearn.linear_model import Ridge

from storage import StorageError, StorageManager


def test_storage_mode_labels_distinguish_local_mock_and_live(tmp_path: Path) -> None:
    local_mgr = StorageManager(backend="local", data_dir=tmp_path / "d1", artifacts_dir=tmp_path / "a1")
    mock_mgr = StorageManager(
        backend="mock_s3",
        bucket_name="sim-bucket",
        data_dir=tmp_path / "d2",
        artifacts_dir=tmp_path / "a2",
    )
    live_mgr = StorageManager(
        backend="s3",
        bucket_name="live-bucket",
        data_dir=tmp_path / "d3",
        artifacts_dir=tmp_path / "a3",
    )

    assert local_mgr.storage_mode == "LOCAL"
    assert not local_mgr.is_s3
    assert local_mgr.get_status()["mode"] == "LOCAL"

    assert mock_mgr.storage_mode == "MOCK S3"
    assert mock_mgr.is_mock_s3 and mock_mgr.is_s3
    assert not mock_mgr.is_live_s3

    assert live_mgr.storage_mode == "LIVE AWS S3"
    assert live_mgr.is_live_s3 and live_mgr.is_s3
    assert not live_mgr.is_mock_s3


def test_moto_bucket_creation_and_status_isolated_from_real_aws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Remove any host AWS env vars to prove mock_s3 never relies on or contacts real AWS
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    with StorageManager(
        backend="mock_s3",
        aws_region="ap-south-1",
        bucket_name="salessphere-moto-test",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    ) as mgr:
        bucket_res = mgr.ensure_bucket()
        assert bucket_res["created"] is True
        assert bucket_res["exists"] is True
        assert bucket_res["mode"] == "MOCK S3"

        # Second call sees existing bucket without re-creating
        second_res = mgr.ensure_bucket()
        assert second_res["created"] is False
        assert second_res["exists"] is True

        status = mgr.get_status()
        assert status["mode"] == "MOCK S3"
        assert status["is_mock"] is True
        assert status["s3_connected"] is True
        assert status["bucket_name"] == "salessphere-moto-test"


def test_moto_dataset_upload_download_and_integrity(tmp_path: Path) -> None:
    src_csv = tmp_path / "retail_sample.csv"
    src_csv.write_text(
        "InvoiceNo,StockCode,Quantity,UnitPrice\n5001,SKU1001,4,12.5\n5002,SKU1002,2,42.0\n",
        encoding="utf-8",
    )
    downloaded_csv = tmp_path / "restored" / "retail_sample.csv"

    with StorageManager(
        backend="mock_s3",
        aws_region="ap-south-1",
        bucket_name="salessphere-datasets",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    ) as mgr:
        mgr.create_bucket()
        up = mgr.upload_dataset(src_csv, remote_key="datasets/retail_sample.csv")
        assert up["mode"] == "MOCK S3"
        assert up["location"] == "s3://salessphere-datasets/datasets/retail_sample.csv"

        out_path = mgr.download_dataset("datasets/retail_sample.csv", downloaded_csv)
        assert out_path.read_bytes() == src_csv.read_bytes()
        assert mgr.verify_remote_object_integrity("datasets/retail_sample.csv", out_path) is True


def test_moto_ml_model_storage_and_retrieval(tmp_path: Path) -> None:
    X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 5.0], [4.0, 7.0]])
    y = np.array([10.0, 15.0, 22.0, 29.0])
    model = Ridge(alpha=1.0).fit(X, y)
    expected_pred = model.predict(np.array([[5.0, 8.0]]))

    model_file = tmp_path / "forecast_model.joblib"
    joblib.dump(model, model_file)
    restored_file = tmp_path / "downloaded" / "forecast_model.joblib"

    with StorageManager(
        backend="mock_s3",
        aws_region="ap-south-1",
        bucket_name="salessphere-models",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    ) as mgr:
        mgr.create_bucket()
        up = mgr.upload_artifact(model_file, remote_key="artifacts/forecast_model.joblib")
        assert up["mode"] == "MOCK S3"

        dl_path = mgr.download_artifact("artifacts/forecast_model.joblib", restored_file)
        assert mgr.verify_remote_object_integrity("artifacts/forecast_model.joblib", dl_path) is True

        loaded_model = joblib.load(dl_path)
        np.testing.assert_allclose(loaded_model.predict(np.array([[5.0, 8.0]])), expected_pred)


def test_moto_evaluation_report_storage_and_retrieval(tmp_path: Path) -> None:
    metrics_payload = {
        "selected_model": "Ridge Regression",
        "val_mae": 24.2977,
        "test_mae": 60.6278,
        "test_wape": 47.03,
    }

    with StorageManager(
        backend="mock_s3",
        aws_region="ap-south-1",
        bucket_name="salessphere-reports",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    ) as mgr:
        mgr.create_bucket()
        saved = mgr.save_evaluation_report(metrics_payload, filename="model_metrics.json")
        assert saved["mode"] == "MOCK S3"
        assert saved["location"] == "s3://salessphere-reports/reports/model_metrics.json"

        # Delete local copy and verify retrieval directly from simulated S3
        local_report = tmp_path / "artifacts" / "model_metrics.json"
        local_report.unlink()
        assert not local_report.exists()

        reloaded = mgr.load_evaluation_report(filename="model_metrics.json", prefer_remote=True)
        assert reloaded == metrics_payload
        assert mgr.verify_remote_object_integrity("reports/model_metrics.json", local_report) is True


def test_moto_exception_handling_and_local_fallback(tmp_path: Path) -> None:
    sample_file = tmp_path / "data_sample.csv"
    sample_file.write_text("x,y\n1,2\n", encoding="utf-8")

    # Missing bucket without fallback raises StorageError
    with StorageManager(
        backend="mock_s3",
        aws_region="ap-south-1",
        bucket_name="nonexistent-bucket-xyz",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        fallback_to_local=False,
    ) as strict_mgr:
        with pytest.raises(StorageError, match="Failed to upload dataset"):
            strict_mgr.upload_dataset(sample_file)
        with pytest.raises(StorageError, match="Failed to download artifact"):
            strict_mgr.download_artifact("artifacts/missing.joblib", tmp_path / "missing.joblib")

    # With fallback_to_local=True, S3 failure gracefully falls back to local filesystem
    with StorageManager(
        backend="mock_s3",
        aws_region="ap-south-1",
        bucket_name="nonexistent-bucket-xyz",
        data_dir=tmp_path / "data_fb",
        artifacts_dir=tmp_path / "art_fb",
        fallback_to_local=True,
    ) as fb_mgr:
        res = fb_mgr.upload_dataset(sample_file)
        assert res["mode"] == "LOCAL"
        assert res["fallback_used"] is True
        assert Path(res["location"]).exists()


def test_live_s3_refuses_auto_bucket_creation_and_moto_decorator_isolation(tmp_path: Path) -> None:
    live_mgr = StorageManager(
        backend="s3",
        bucket_name="should-not-create-live",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    with pytest.raises(StorageError, match="restricted to MOCK S3"):
        live_mgr.create_bucket()

    # Also verify compatibility with external @mock_aws decorator
    with mock_aws():
        import boto3

        client = boto3.client("s3", region_name="ap-south-1")
        mgr = StorageManager(
            backend="mock_s3",
            aws_region="ap-south-1",
            bucket_name="decorator-bucket",
            data_dir=tmp_path / "d_dec",
            artifacts_dir=tmp_path / "a_dec",
            s3_client=client,
        )
        assert mgr.ensure_bucket()["created"] is True
        report = mgr.save_evaluation_report({"ok": True}, filename="check.json")
        assert report["location"] == "s3://decorator-bucket/reports/check.json"
