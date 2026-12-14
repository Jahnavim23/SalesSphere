"""Shared portable service layer enabling SalesSphere to run with or without a separate FastAPI server."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from analytics import (
    compute_rfm_segmentation,
    generate_recommendations,
    load_dataset_metadata,
)
from database import DatabaseManager
from forecasting import ForecasterService
from setup_project import initialize_project
from storage import StorageManager


PROJECT_ROOT = Path(__file__).resolve().parent


class SalesSphereService:
    """Unified business logic facade backed by SQLite, Scikit-learn artifacts, and StorageManager."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        artifacts_dir: Optional[str | Path] = None,
        data_dir: Optional[str | Path] = None,
    ) -> None:
        self.data_dir = Path(data_dir or os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
        self.artifacts_dir = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))
        self.db_path = Path(db_path or os.getenv("DB_PATH", str(self.data_dir / "salessphere.db")))

        self.storage = StorageManager(data_dir=self.data_dir, artifacts_dir=self.artifacts_dir)
        self.db = DatabaseManager(self.db_path)
        self.forecaster = ForecasterService(artifacts_dir=self.artifacts_dir)
        self._ensure_ready()

    def _ensure_ready(self) -> None:
        """Reuse existing DB/artifacts when present; initialize or recover automatically only if needed."""
        needs_db_init = not self.db_path.exists() or self.db.get_table_counts()["transactions"] == 0
        if needs_db_init:
            initialize_project(
                data_dir=self.data_dir,
                artifacts_dir=self.artifacts_dir,
                db_path=self.db_path,
                force_retrain=False,
            )

        if not self.forecaster.is_loaded:
            meta = load_dataset_metadata(self.artifacts_dir / "dataset_metadata.json")
            self.forecaster.load_or_recover(
                db=self.db,
                dataset_fingerprint=meta.get("dataset_fingerprint", ""),
            )

    def health(self) -> Dict[str, Any]:
        counts = self.db.get_table_counts()
        db_ready = counts["transactions"] > 0
        return {
            "status": "ok" if (db_ready and self.forecaster.is_loaded) else "degraded",
            "service": "SalesSphere",
            "database_ready": db_ready,
            "models_loaded": self.forecaster.is_loaded,
            "storage_backend": self.storage.backend,
            "storage_mode": self.storage.storage_mode,
            "table_counts": counts,
            "runtime_mode": "Embedded Cloud Service",
        }

    def analytics_summary(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        stock_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        kpis = self.db.get_summary_kpis(start_date=start_date, end_date=end_date, stock_code=stock_code)
        countries = self.db.get_revenue_by_country(start_date=start_date, end_date=end_date, stock_code=stock_code)
        metadata = load_dataset_metadata(self.artifacts_dir / "dataset_metadata.json")
        return {
            "kpis": kpis,
            "revenue_by_country": countries,
            "dataset_metadata": metadata,
            "currency": metadata.get("currency", "GBP"),
        }

    def analytics_trends(
        self,
        freq: str = "monthly",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        stock_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        trends = self.db.get_sales_trends(
            freq=freq, start_date=start_date, end_date=end_date, stock_code=stock_code
        )
        return {"freq": freq, "trends": trends}

    def analytics_products(
        self,
        limit: int = 10,
        sort_by: str = "revenue",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        products = self.db.get_top_products(
            limit=limit, sort_by=sort_by, start_date=start_date, end_date=end_date
        )
        return {"sort_by": sort_by, "limit": limit, "products": products}

    def customer_segments(self) -> Dict[str, Any]:
        return compute_rfm_segmentation(self.db.get_customer_rfm_base())

    def list_products(self) -> Dict[str, Any]:
        all_products = self.db.get_products_list()
        forecastable = {p["stock_code"] for p in self.forecaster.get_supported_products()}
        for item in all_products:
            item["forecast_supported"] = item["stock_code"] in forecastable
        return {
            "total_products": len(all_products),
            "forecastable_products": self.forecaster.get_supported_products(),
            "products": all_products,
        }

    def forecast_demand(self, product_id: str, horizon: int = 4) -> Dict[str, Any]:
        return self.forecaster.predict(stock_code=product_id, horizon=int(horizon))

    def model_metrics(self) -> Dict[str, Any]:
        metadata = load_dataset_metadata(self.artifacts_dir / "dataset_metadata.json")
        return {
            "metrics": self.forecaster.metrics,
            "dataset_metadata": metadata,
            "storage_status": self.storage.get_status(),
        }

    def recommendations(self) -> Dict[str, Any]:
        segments = self.customer_segments()
        return {"recommendations": generate_recommendations(self.db, segments["segment_summary"])}
