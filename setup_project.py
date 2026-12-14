"""One-step project initializer: dataset ingestion, cleaning, SQLite load, and ML training."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from analytics import (
    clean_and_preprocess,
    load_dataset_metadata,
    load_raw_dataset,
    resolve_dataset_source,
    save_dataset_metadata,
)
from database import DatabaseManager
from forecasting import train_and_evaluate_models
from storage import StorageManager


def initialize_project(
    data_dir: str | Path = "data",
    artifacts_dir: str | Path = "artifacts",
    db_path: str | Path = "data/salessphere.db",
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Run complete data pipeline, SQLite import, and model training idempotently."""
    d_dir = Path(data_dir)
    a_dir = Path(artifacts_dir)
    d_dir.mkdir(parents=True, exist_ok=True)
    a_dir.mkdir(parents=True, exist_ok=True)

    storage = StorageManager(data_dir=d_dir, artifacts_dir=a_dir)
    db = DatabaseManager(db_path=db_path)

    processed_cache = d_dir / "processed_transactions.csv"
    metadata_path = a_dir / "dataset_metadata.json"

    raw_path, dataset_source, is_synthetic, currency = resolve_dataset_source(d_dir)
    existing_meta = load_dataset_metadata(metadata_path)
    counts = db.get_table_counts()

    # Reuse cached preprocessing if processed file, metadata, and DB rows exist
    if (
        processed_cache.exists()
        and existing_meta.get("dataset_source") == dataset_source
        and counts["transactions"] > 0
        and not force_retrain
    ):
        stats = existing_meta
        import_stats = {"inserted_transactions": 0, "skipped_duplicates": counts["transactions"]}
    else:
        raw_df = load_raw_dataset(raw_path)
        cleaned_df, stats = clean_and_preprocess(
            raw_df,
            dataset_source=dataset_source,
            is_synthetic=is_synthetic,
            currency=currency,
        )
        cleaned_df.to_csv(processed_cache, index=False)
        save_dataset_metadata(stats, metadata_path)

        db.initialize_schema()
        import_stats = db.insert_transactions_batch(cleaned_df)
        counts = db.get_table_counts()

    metrics_report = train_and_evaluate_models(
        db=db,
        artifacts_dir=a_dir,
        dataset_fingerprint=stats.get("dataset_fingerprint", ""),
        force_retrain=force_retrain,
    )

    # Sync artifacts if S3 backend is explicitly configured
    if storage.is_s3 and storage.bucket_name:
        try:
            storage.upload_dataset(raw_path)
            storage.upload_artifact(a_dir / "forecast_models.joblib")
            storage.save_evaluation_report(metrics_report)
        except Exception as exc:
            print(f"[SalesSphere] Warning: S3 sync skipped/failed: {exc}")

    return {
        "dataset_stats": stats,
        "import_stats": import_stats,
        "table_counts": counts,
        "selected_model": metrics_report["selected_model"],
        "selected_model_metrics": metrics_report["selected_model_metrics"],
        "total_training_duration_sec": metrics_report["total_training_duration_sec"],
    }


if __name__ == "__main__":
    import sys

    force_flag = "--force" in sys.argv
    summary = initialize_project(
        data_dir=os.getenv("DATA_DIR", "data"),
        artifacts_dir=os.getenv("ARTIFACTS_DIR", "artifacts"),
        db_path=os.getenv("DB_PATH", "data/salessphere.db"),
        force_retrain=force_flag,
    )
    print("SalesSphere initialization complete:")
    print(f"  Source        : {summary['dataset_stats']['dataset_source']}")
    print(f"  Original Rows : {summary['dataset_stats']['original_records']}")
    print(f"  Cleaned Rows  : {summary['dataset_stats']['cleaned_records']}")
    print(f"  DB Counts     : {summary['table_counts']}")
    print(f"  Selected Model: {summary['selected_model']}")
    print(f"  Test Metrics  : {summary['selected_model_metrics']}")
