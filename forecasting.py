"""Weekly product-level demand forecasting pipeline for SalesSphere."""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from database import DatabaseManager


FEATURE_COLUMNS = [
    "week_of_year",
    "month",
    "lag_1",
    "lag_2",
    "lag_4",
    "rolling_mean_4",
    "rolling_mean_8",
]


def _to_week_monday(dt_series: pd.Series) -> pd.Series:
    """Normalize dates to the Monday of their calendar week."""
    dt = pd.to_datetime(dt_series).dt.normalize()
    return dt - pd.to_timedelta(dt.dt.weekday, unit="D")


def select_top_products(weekly_raw_df: pd.DataFrame, top_n: int = 10, min_active_weeks: int = 12) -> List[str]:
    """Select top N products with sufficient historical observations ordered by units sold."""
    if weekly_raw_df.empty:
        return []
    df = weekly_raw_df.copy()
    df["week_start"] = _to_week_monday(df["tx_date"])

    agg = (
        df.groupby("stock_code", as_index=False)
        .agg(
            total_units=("units_sold", "sum"),
            active_weeks=("week_start", "nunique"),
        )
        .sort_values("total_units", ascending=False)
    )
    eligible = agg[agg["active_weeks"] >= min_active_weeks]
    if eligible.empty:
        eligible = agg
    return eligible.head(top_n)["stock_code"].tolist()


def build_weekly_series_for_products(
    weekly_raw_df: pd.DataFrame, stock_codes: Optional[List[str]] = None
) -> pd.DataFrame:
    """Create a contiguous weekly time-series grid (Mondays) for each selected product."""
    if weekly_raw_df.empty:
        return pd.DataFrame(columns=["stock_code", "description", "week_start", "units_sold"])

    df = weekly_raw_df.copy()
    df["week_start"] = _to_week_monday(df["tx_date"])

    if stock_codes is None:
        stock_codes = select_top_products(df)

    df = df[df["stock_code"].isin(stock_codes)]
    if df.empty:
        return pd.DataFrame(columns=["stock_code", "description", "week_start", "units_sold"])

    desc_map = df.groupby("stock_code")["description"].first().to_dict()
    min_week = df["week_start"].min()
    max_week = df["week_start"].max()
    all_weeks = pd.date_range(start=min_week, end=max_week, freq="7D")

    weekly_agg = (
        df.groupby(["stock_code", "week_start"], as_index=False)["units_sold"]
        .sum()
    )

    frames = []
    for code in stock_codes:
        grid = pd.DataFrame({"stock_code": code, "week_start": all_weeks})
        merged = grid.merge(
            weekly_agg[weekly_agg["stock_code"] == code],
            on=["stock_code", "week_start"],
            how="left",
        )
        merged["units_sold"] = merged["units_sold"].fillna(0.0).astype(float)
        merged["description"] = desc_map.get(code, code)
        frames.append(merged)

    return pd.concat(frames, ignore_index=True).sort_values(["stock_code", "week_start"]).reset_index(drop=True)


def create_lag_features(product_weekly_df: pd.DataFrame) -> pd.DataFrame:
    """Generate strict causal calendar, lag, and rolling mean features per product."""
    if product_weekly_df.empty:
        return product_weekly_df.copy()

    df = product_weekly_df.sort_values(["stock_code", "week_start"]).copy()
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_start"].dt.month.astype(int)

    # Shift before rolling to strictly prevent target leakage
    grouped = df.groupby("stock_code")["units_sold"]
    df["lag_1"] = grouped.shift(1)
    df["lag_2"] = grouped.shift(2)
    df["lag_4"] = grouped.shift(4)
    df["rolling_mean_4"] = grouped.transform(lambda s: s.shift(1).rolling(window=4, min_periods=4).mean())
    df["rolling_mean_8"] = grouped.transform(lambda s: s.shift(1).rolling(window=8, min_periods=8).mean())

    return df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and WAPE safely."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    if len(y_t) == 0:
        return {"mae": 0.0, "rmse": 0.0, "wape": 0.0}

    abs_err = np.abs(y_t - y_p)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    denom = float(np.sum(np.abs(y_t)))
    wape = float((np.sum(abs_err) / denom) * 100.0) if denom > 0 else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape": round(wape, 2),
    }


def chronological_split(
    feature_df: pd.DataFrame, train_ratio: float = 0.65, val_ratio: float = 0.175
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-series panel chronologically by unique sorted weeks without shuffling."""
    unique_weeks = np.sort(feature_df["week_start"].unique())
    n_weeks = len(unique_weeks)
    if n_weeks < 6:
        raise ValueError(f"Insufficient weekly history ({n_weeks} feature weeks) for train/val/test split.")

    train_end_idx = max(2, int(np.floor(n_weeks * train_ratio)))
    val_end_idx = max(train_end_idx + 1, int(np.floor(n_weeks * (train_ratio + val_ratio))))
    if val_end_idx >= n_weeks:
        val_end_idx = n_weeks - 1
        train_end_idx = max(1, val_end_idx - 1)

    train_weeks = set(unique_weeks[:train_end_idx])
    val_weeks = set(unique_weeks[train_end_idx:val_end_idx])
    test_weeks = set(unique_weeks[val_end_idx:])

    train_df = feature_df[feature_df["week_start"].isin(train_weeks)].copy()
    val_df = feature_df[feature_df["week_start"].isin(val_weeks)].copy()
    test_df = feature_df[feature_df["week_start"].isin(test_weeks)].copy()
    return train_df, val_df, test_df


def _build_ridge_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["stock_code"]),
            ("num", StandardScaler(), FEATURE_COLUMNS),
        ]
    )
    return Pipeline([("prep", pre), ("model", Ridge(alpha=1.0))])


def _build_hgbr_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["stock_code"]),
            ("num", "passthrough", FEATURE_COLUMNS),
        ]
    )
    return Pipeline(
        [
            ("prep", pre),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.06,
                    min_samples_leaf=10,
                    random_state=42,
                ),
            ),
        ]
    )


def _predict_model(model_name: str, model_obj: Any, df: pd.DataFrame) -> np.ndarray:
    if model_name == "Naive Last-Week Baseline":
        preds = df["lag_1"].to_numpy(dtype=float)
    else:
        preds = model_obj.predict(df[["stock_code"] + FEATURE_COLUMNS])
    return np.maximum(0.0, preds)


def train_and_evaluate_models(
    db: DatabaseManager,
    artifacts_dir: str | Path = "artifacts",
    dataset_fingerprint: str = "",
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Train, validate, select, and test demand forecasting models and persist artifacts."""
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = art_dir / "forecast_models.joblib"
    metrics_path = art_dir / "model_metrics.json"

    if not force_retrain and bundle_path.exists() and metrics_path.exists():
        existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if dataset_fingerprint and existing_metrics.get("dataset_fingerprint") == dataset_fingerprint:
            return existing_metrics

    weekly_raw = db.get_weekly_product_demand()
    top_products = select_top_products(weekly_raw, top_n=10, min_active_weeks=10)
    weekly_series = build_weekly_series_for_products(weekly_raw, top_products)
    feature_df = create_lag_features(weekly_series)

    train_df, val_df, test_df = chronological_split(feature_df)
    X_cols = ["stock_code"] + FEATURE_COLUMNS
    y_train = train_df["units_sold"].to_numpy(dtype=float)

    candidates = [
        ("Naive Last-Week Baseline", None),
        ("Ridge Regression", _build_ridge_pipeline()),
        ("HistGradientBoostingRegressor", _build_hgbr_pipeline()),
    ]

    trained_models: Dict[str, Any] = {}
    comparison: List[Dict[str, Any]] = []

    for name, pipeline in candidates:
        t0 = time.perf_counter()
        if pipeline is not None:
            pipeline.fit(train_df[X_cols], y_train)
        train_dur = round(time.perf_counter() - t0, 4)

        val_preds = _predict_model(name, pipeline, val_df)
        val_metrics = compute_regression_metrics(val_df["units_sold"].to_numpy(dtype=float), val_preds)

        t_inf0 = time.perf_counter()
        test_preds = _predict_model(name, pipeline, test_df)
        pred_latency_ms = round(((time.perf_counter() - t_inf0) / max(1, len(test_df))) * 1000.0, 4)
        test_metrics = compute_regression_metrics(test_df["units_sold"].to_numpy(dtype=float), test_preds)

        trained_models[name] = pipeline
        comparison.append(
            {
                "model_name": name,
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_wape": val_metrics["wape"],
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_wape": test_metrics["wape"],
                "training_duration_sec": train_dur,
                "prediction_latency_ms": pred_latency_ms,
            }
        )

    # Select best model strictly by validation MAE (RMSE tie-breaker)
    best_entry = min(comparison, key=lambda m: (m["val_mae"], m["val_rmse"]))
    selected_model_name = best_entry["model_name"]
    selected_model_obj = trained_models[selected_model_name]

    # Store test actual-vs-predicted per product for the selected model
    test_eval_df = test_df[["stock_code", "description", "week_start", "units_sold"]].copy()
    test_eval_df["predicted_units"] = np.round(
        _predict_model(selected_model_name, selected_model_obj, test_df), 2
    )
    test_eval_df["week_start"] = test_eval_df["week_start"].dt.strftime("%Y-%m-%d")

    actual_vs_predicted_by_product: Dict[str, List[Dict[str, Any]]] = {}
    for code, grp in test_eval_df.groupby("stock_code"):
        actual_vs_predicted_by_product[str(code)] = [
            {
                "week_start": row["week_start"],
                "actual_units": round(float(row["units_sold"]), 2),
                "predicted_units": round(float(row["predicted_units"]), 2),
            }
            for row in grp.sort_values("week_start").to_dict("records")
        ]

    # Refit selected ML model on train+val before recursive future forecasting?
    # Note: Keep evaluation metrics strictly from untouched test set, and save both test-evaluated model
    # and full-history refit for production future forecasts while preserving untouched test metrics!
    full_train_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    production_model = selected_model_obj
    if selected_model_name == "Ridge Regression":
        production_model = _build_ridge_pipeline().fit(
            full_train_df[X_cols], full_train_df["units_sold"].to_numpy(dtype=float)
        )
    elif selected_model_name == "HistGradientBoostingRegressor":
        production_model = _build_hgbr_pipeline().fit(
            full_train_df[X_cols], full_train_df["units_sold"].to_numpy(dtype=float)
        )

    # Prepare compact weekly history per product
    history_by_product: Dict[str, Dict[str, Any]] = {}
    for code, grp in weekly_series.groupby("stock_code"):
        ordered = grp.sort_values("week_start")
        history_by_product[str(code)] = {
            "description": str(ordered["description"].iloc[0]),
            "weeks": ordered["week_start"].dt.strftime("%Y-%m-%d").tolist(),
            "units": [float(u) for u in ordered["units_sold"].tolist()],
        }

    bundle = {
        "selected_model_name": selected_model_name,
        "selected_model": production_model,
        "all_models": trained_models,
        "top_products": top_products,
        "feature_columns": FEATURE_COLUMNS,
        "history_by_product": history_by_product,
        "dataset_fingerprint": dataset_fingerprint,
    }
    joblib.dump(bundle, bundle_path)

    total_train_duration = round(sum(c["training_duration_sec"] for c in comparison), 4)
    metrics_report: Dict[str, Any] = {
        "dataset_fingerprint": dataset_fingerprint,
        "selected_model": selected_model_name,
        "selection_criterion": "Lowest validation MAE",
        "top_products_count": len(top_products),
        "top_products": [
            {"stock_code": code, "description": history_by_product[code]["description"]}
            for code in top_products
            if code in history_by_product
        ],
        "split_sizes": {
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_weeks": int(train_df["week_start"].nunique()),
            "validation_weeks": int(val_df["week_start"].nunique()),
            "test_weeks": int(test_df["week_start"].nunique()),
        },
        "selected_model_metrics": best_entry,
        "total_training_duration_sec": total_train_duration,
        "model_comparison": comparison,
        "actual_vs_predicted": actual_vs_predicted_by_product,
    }
    metrics_path.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
    return metrics_report


class ForecasterService:
    """In-memory forecast service loaded once at API startup."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.bundle_path = self.artifacts_dir / "forecast_models.joblib"
        self.metrics_path = self.artifacts_dir / "model_metrics.json"
        self.bundle: Optional[Dict[str, Any]] = None
        self.metrics: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        """Load trained model bundle and evaluation metrics into memory."""
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")
        if not self.metrics_path.exists():
            raise FileNotFoundError(f"Metrics file not found: {self.metrics_path}")
        self.bundle = joblib.load(self.bundle_path)
        self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def load_or_recover(self, db: DatabaseManager, dataset_fingerprint: str = "") -> bool:
        """Load saved model bundle; if incompatible with runtime libraries, regenerate once from SQLite."""
        recovered = False
        if self.bundle_path.exists() and self.metrics_path.exists():
            try:
                self.load()
                if isinstance(self.bundle, dict) and "selected_model" in self.bundle:
                    return False
            except (
                AttributeError,
                ModuleNotFoundError,
                ImportError,
                ValueError,
                TypeError,
                EOFError,
                KeyError,
                pickle.UnpicklingError,
            ) as exc:
                logging.warning(
                    "[SalesSphere] Incompatible model artifact at %s (%s: %s). Regenerating once using existing SQLite dataset.",
                    self.bundle_path,
                    type(exc).__name__,
                    exc,
                )
                recovered = True
        else:
            recovered = True

        train_and_evaluate_models(
            db=db,
            artifacts_dir=self.artifacts_dir,
            dataset_fingerprint=dataset_fingerprint,
            force_retrain=True,
        )
        self.load()
        return recovered

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None and self.metrics is not None

    def get_supported_products(self) -> List[Dict[str, str]]:
        if not self.is_loaded or self.bundle is None:
            return []
        hist = self.bundle["history_by_product"]
        return [
            {"stock_code": code, "description": hist[code]["description"]}
            for code in self.bundle["top_products"]
            if code in hist
        ]

    def predict(self, stock_code: str, horizon: int = 4) -> Dict[str, Any]:
        """Perform recursive multi-step weekly demand forecasting for 1, 2, or 4 weeks."""
        if not self.is_loaded or self.bundle is None or self.metrics is None:
            raise RuntimeError("Forecasting models are not loaded.")
        if horizon not in (1, 2, 4):
            raise ValueError("Forecast horizon must be 1, 2, or 4 weeks.")

        history_map = self.bundle["history_by_product"]
        if stock_code not in history_map:
            supported = ", ".join(self.bundle["top_products"])
            raise KeyError(
                f"Product '{stock_code}' is not in the forecasted top-10 products ({supported})."
            )

        t0 = time.perf_counter()
        prod_hist = history_map[stock_code]
        weeks = list(prod_hist["weeks"])
        series = list(prod_hist["units"])
        last_week_dt = pd.Timestamp(weeks[-1])

        model_name = self.bundle["selected_model_name"]
        model_obj = self.bundle["selected_model"]

        forecasts: List[Dict[str, Any]] = []
        for step in range(1, horizon + 1):
            target_dt = last_week_dt + pd.Timedelta(weeks=step)
            lag_1 = float(series[-1])
            lag_2 = float(series[-2]) if len(series) >= 2 else lag_1
            lag_4 = float(series[-4]) if len(series) >= 4 else lag_2
            rm_4 = float(np.mean(series[-4:])) if len(series) >= 4 else float(np.mean(series))
            rm_8 = float(np.mean(series[-8:])) if len(series) >= 8 else float(np.mean(series))

            row_df = pd.DataFrame(
                [
                    {
                        "stock_code": stock_code,
                        "week_of_year": int(target_dt.isocalendar().week),
                        "month": int(target_dt.month),
                        "lag_1": lag_1,
                        "lag_2": lag_2,
                        "lag_4": lag_4,
                        "rolling_mean_4": rm_4,
                        "rolling_mean_8": rm_8,
                    }
                ]
            )
            pred_val = float(_predict_model(model_name, model_obj, row_df)[0])
            pred_val = max(0.0, round(pred_val, 2))
            series.append(pred_val)
            forecasts.append(
                {
                    "step": step,
                    "week_start": target_dt.strftime("%Y-%m-%d"),
                    "predicted_units": pred_val,
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        historical = [
            {"week_start": w, "units_sold": round(float(u), 2)}
            for w, u in zip(prod_hist["weeks"], prod_hist["units"])
        ]
        actual_vs_pred = self.metrics.get("actual_vs_predicted", {}).get(stock_code, [])

        return {
            "stock_code": stock_code,
            "description": prod_hist["description"],
            "horizon_weeks": horizon,
            "selected_model": model_name,
            "prediction_latency_ms": latency_ms,
            "total_predicted_units": round(sum(f["predicted_units"] for f in forecasts), 2),
            "historical": historical,
            "forecast": forecasts,
            "actual_vs_predicted": actual_vs_pred,
        }
