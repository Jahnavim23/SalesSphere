"""FastAPI REST backend for SalesSphere."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analytics import (
    compute_rfm_segmentation,
    generate_recommendations,
    load_dataset_metadata,
)
from database import DatabaseManager
from forecasting import ForecasterService
from storage import StorageManager


class HealthResponse(BaseModel):
    status: str
    service: str
    database_ready: bool
    models_loaded: bool
    storage_backend: str
    storage_mode: str
    table_counts: Dict[str, int]


class ForecastItem(BaseModel):
    step: int
    week_start: str
    predicted_units: float


class ForecastResponse(BaseModel):
    stock_code: str
    description: str
    horizon_weeks: int
    selected_model: str
    prediction_latency_ms: float
    total_predicted_units: float
    historical: List[Dict[str, Any]]
    forecast: List[ForecastItem]
    actual_vs_predicted: List[Dict[str, Any]]


def create_app(
    db_path: Optional[str | Path] = None,
    artifacts_dir: Optional[str | Path] = None,
    data_dir: Optional[str | Path] = None,
) -> FastAPI:
    """Application factory enabling clean configuration for production and tests."""
    resolved_db = Path(db_path or os.getenv("DB_PATH", "data/salessphere.db"))
    resolved_artifacts = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))
    resolved_data = Path(data_dir or os.getenv("DATA_DIR", "data"))

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        db = DatabaseManager(resolved_db)
        storage = StorageManager(data_dir=resolved_data, artifacts_dir=resolved_artifacts)
        forecaster = ForecasterService(artifacts_dir=resolved_artifacts)

        if db.get_table_counts()["transactions"] > 0:
            meta = load_dataset_metadata(resolved_artifacts / "dataset_metadata.json")
            forecaster.load_or_recover(db=db, dataset_fingerprint=meta.get("dataset_fingerprint", ""))
        elif forecaster.bundle_path.exists() and forecaster.metrics_path.exists():
            forecaster.load()

        app_instance.state.db = db
        app_instance.state.storage = storage
        app_instance.state.forecaster = forecaster
        app_instance.state.cache = {}
        try:
            yield
        finally:
            storage.close()

    app = FastAPI(
        title="SalesSphere API",
        description="Cloud-Based Customer Experience & Sales Demand Forecasting System REST API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    def _get_state() -> tuple[DatabaseManager, StorageManager, ForecasterService, Dict[str, Any]]:
        return (
            app.state.db,
            app.state.storage,
            app.state.forecaster,
            app.state.cache,
        )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        db, storage, forecaster, _ = _get_state()
        counts = db.get_table_counts()
        db_ready = counts["transactions"] > 0
        return HealthResponse(
            status="ok" if (db_ready and forecaster.is_loaded) else "degraded",
            service="SalesSphere",
            database_ready=db_ready,
            models_loaded=forecaster.is_loaded,
            storage_backend=storage.backend,
            storage_mode=storage.storage_mode,
            table_counts=counts,
        )

    @app.get("/analytics/summary", tags=["Analytics"])
    def analytics_summary(
        start_date: Optional[str] = Query(None, description="Filter start date (YYYY-MM-DD)"),
        end_date: Optional[str] = Query(None, description="Filter end date (YYYY-MM-DD)"),
        stock_code: Optional[str] = Query(None, description="Optional product stock code filter"),
    ) -> Dict[str, Any]:
        db, storage, _, cache = _get_state()
        cache_key = ("summary", start_date, end_date, stock_code)
        if cache_key in cache:
            return cache[cache_key]

        kpis = db.get_summary_kpis(start_date=start_date, end_date=end_date, stock_code=stock_code)
        countries = db.get_revenue_by_country(start_date=start_date, end_date=end_date, stock_code=stock_code)
        metadata = load_dataset_metadata(storage.artifacts_dir / "dataset_metadata.json")
        result = {
            "kpis": kpis,
            "revenue_by_country": countries,
            "dataset_metadata": metadata,
            "currency": metadata.get("currency", "GBP"),
        }
        cache[cache_key] = result
        return result

    @app.get("/analytics/trends", tags=["Analytics"])
    def analytics_trends(
        freq: str = Query("monthly", pattern="^(monthly|weekly)$"),
        start_date: Optional[str] = Query(None),
        end_date: Optional[str] = Query(None),
        stock_code: Optional[str] = Query(None),
    ) -> Dict[str, Any]:
        db, _, _, cache = _get_state()
        cache_key = ("trends", freq, start_date, end_date, stock_code)
        if cache_key in cache:
            return cache[cache_key]

        trends = db.get_sales_trends(freq=freq, start_date=start_date, end_date=end_date, stock_code=stock_code)
        result = {"freq": freq, "trends": trends}
        cache[cache_key] = result
        return result

    @app.get("/analytics/products", tags=["Analytics"])
    def analytics_products(
        limit: int = Query(10, ge=1, le=50),
        sort_by: str = Query("revenue", pattern="^(revenue|units)$"),
        start_date: Optional[str] = Query(None),
        end_date: Optional[str] = Query(None),
    ) -> Dict[str, Any]:
        db, _, _, cache = _get_state()
        cache_key = ("top_products", limit, sort_by, start_date, end_date)
        if cache_key in cache:
            return cache[cache_key]

        products = db.get_top_products(
            limit=limit, sort_by=sort_by, start_date=start_date, end_date=end_date
        )
        result = {"sort_by": sort_by, "limit": limit, "products": products}
        cache[cache_key] = result
        return result

    @app.get("/customers/segments", tags=["Customers"])
    def customer_segments() -> Dict[str, Any]:
        db, _, _, cache = _get_state()
        if "segments" in cache:
            return cache["segments"]

        rfm_base = db.get_customer_rfm_base()
        segmentation = compute_rfm_segmentation(rfm_base)
        cache["segments"] = segmentation
        return segmentation

    @app.get("/products", tags=["Products"])
    def list_products() -> Dict[str, Any]:
        db, _, forecaster, cache = _get_state()
        if "products" in cache:
            return cache["products"]

        all_products = db.get_products_list()
        forecastable = {p["stock_code"] for p in forecaster.get_supported_products()}
        for item in all_products:
            item["forecast_supported"] = item["stock_code"] in forecastable
        result = {
            "total_products": len(all_products),
            "forecastable_products": forecaster.get_supported_products(),
            "products": all_products,
        }
        cache["products"] = result
        return result

    @app.get("/forecast", response_model=ForecastResponse, tags=["Forecasting"])
    def forecast_demand(
        product_id: Optional[str] = Query(None, description="Product StockCode to forecast"),
        stock_code: Optional[str] = Query(None, description="Alias for product_id"),
        horizon: int = Query(4, description="Forecast horizon in weeks (1, 2, or 4)"),
    ) -> ForecastResponse:
        _, _, forecaster, _ = _get_state()
        code = (product_id or stock_code or "").strip()
        if not code:
            raise HTTPException(status_code=422, detail="Query parameter 'product_id' is required.")
        if horizon not in (1, 2, 4):
            raise HTTPException(status_code=422, detail="Forecast horizon must be 1, 2, or 4 weeks.")
        if not forecaster.is_loaded:
            raise HTTPException(status_code=503, detail="Forecasting models are not loaded.")

        try:
            result = forecaster.predict(stock_code=code, horizon=horizon)
            return ForecastResponse(**result)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/models/metrics", tags=["Forecasting"])
    def model_metrics() -> Dict[str, Any]:
        _, storage, forecaster, _ = _get_state()
        if not forecaster.is_loaded or forecaster.metrics is None:
            raise HTTPException(status_code=503, detail="Model evaluation metrics are not available.")

        metadata = load_dataset_metadata(storage.artifacts_dir / "dataset_metadata.json")
        return {
            "metrics": forecaster.metrics,
            "dataset_metadata": metadata,
            "storage_status": storage.get_status(),
        }

    @app.get("/recommendations", tags=["Recommendations"])
    def recommendations() -> Dict[str, Any]:
        db, _, _, cache = _get_state()
        if "recommendations" in cache:
            return cache["recommendations"]

        segments = customer_segments()
        recs = generate_recommendations(db, segments["segment_summary"])
        result = {"recommendations": recs}
        cache["recommendations"] = result
        return result

    return app


app = create_app()
