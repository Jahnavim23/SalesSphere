"""Dataset ingestion, cleaning, EDA, RFM segmentation, and rule-based recommendations."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from database import DatabaseManager


REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

UCI_DATASET_CANDIDATES = [
    "Online Retail.xlsx",
    "online_retail.xlsx",
    "online_retail.csv",
    "Online_Retail.csv",
]


def generate_synthetic_retail_dataset(output_path: str | Path, seed: int = 42) -> Path:
    """Generate a deterministic synthetic retail dataset following the UCI Online Retail schema."""
    rng = np.random.default_rng(seed)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    products = [
        ("SKU1001", "Ceramic Coffee Mug Set", 12.50, 1.35),
        ("SKU1002", "Vintage Brass Desk Lamp", 42.00, 0.85),
        ("SKU1003", "Artisan Scented Candle", 14.95, 1.40),
        ("SKU1004", "Stainless Travel Tumbler", 18.50, 1.25),
        ("SKU1005", "Organic Cotton Tote Bag", 9.95, 1.50),
        ("SKU1006", "Bamboo Kitchen Cutting Board", 24.00, 1.05),
        ("SKU1007", "Minimalist Wall Clock", 34.50, 0.80),
        ("SKU1008", "Glass Spice Jar Pack", 19.95, 1.15),
        ("SKU1009", "Woven Throw Blanket", 29.00, 0.95),
        ("SKU1010", "Cast Iron Tea Kettle", 38.00, 0.75),
        ("SKU1011", "Recycled Kraft Gift Wrap", 6.50, 1.60),
        ("SKU1012", "Nordic Porcelain Vase", 22.50, 0.90),
        ("SKU1013", "Leather Bound Journal", 16.00, 1.10),
        ("SKU1014", "Copper Measuring Spoon Set", 13.75, 1.00),
        ("SKU1015", "Botanical Coaster Pack", 8.95, 1.30),
        ("SKU1016", "Weighted Desk Organizer", 27.50, 0.70),
        ("SKU1017", "Matte Black French Press", 31.00, 0.85),
        ("SKU1018", "Linen Table Runner", 21.00, 0.90),
        ("SKU1019", "Wooden Picture Frame", 15.50, 1.05),
        ("SKU1020", "Aromatherapy Diffuser", 26.50, 1.00),
    ]

    countries = [
        "United Kingdom",
        "Germany",
        "France",
        "Netherlands",
        "EIRE",
        "Spain",
        "Australia",
        "Portugal",
    ]
    country_weights = [0.68, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03, 0.02]

    # Create 500 customers with distinct behavioral segments
    num_customers = 500
    customer_ids = [f"C{10001 + i}" for i in range(num_customers)]
    customer_countries = rng.choice(countries, size=num_customers, p=country_weights)

    # Archetypes: 0=Champion, 1=Loyal, 2=Potential, 3=At-Risk, 4=Inactive
    archetypes = rng.choice([0, 1, 2, 3, 4], size=num_customers, p=[0.16, 0.24, 0.24, 0.20, 0.16])
    archetype_orders = {
        0: (14, 24),   # Champions: high order frequency
        1: (7, 13),    # Loyal: regular orders
        2: (3, 6),     # Potential: moderate orders
        3: (2, 5),     # At-Risk: earlier activity
        4: (1, 2),     # Inactive: 1-2 early orders
    }

    start_date = pd.Timestamp("2025-01-06")
    # Build 52 weeks of dates
    week_starts = [start_date + pd.Timedelta(weeks=w) for w in range(52)]

    # Seasonal demand weights across 52 weeks (spring lift + strong Q4 holiday season)
    week_idx = np.arange(52)
    seasonality = (
        1.0
        + 0.18 * np.sin(2 * np.pi * (week_idx - 10) / 52.0)
        + 0.55 * np.exp(-((week_idx - 46) ** 2) / (2 * 3.8 ** 2))
    )
    seasonality = seasonality / seasonality.sum()

    product_weights = np.array([p[3] for p in products], dtype=float)
    product_weights = product_weights / product_weights.sum()

    rows: List[Dict[str, Any]] = []
    invoice_counter = 500001

    for cust_id, cust_country, arch in zip(customer_ids, customer_countries, archetypes):
        low_o, high_o = archetype_orders[int(arch)]
        n_orders = int(rng.integers(low_o, high_o + 1))

        # Control recency via allowed week window per archetype
        if arch == 0:
            allowed_weeks = np.arange(0, 52)
            w_probs = seasonality * np.linspace(0.8, 1.5, 52)
        elif arch == 1:
            allowed_weeks = np.arange(0, 52)
            w_probs = seasonality * np.linspace(0.9, 1.25, 52)
        elif arch == 2:
            allowed_weeks = np.arange(22, 52)
            w_probs = seasonality[22:] * np.linspace(0.8, 1.4, 30)
        elif arch == 3:
            allowed_weeks = np.arange(0, 38)
            w_probs = seasonality[:38] * np.linspace(1.2, 0.6, 38)
        else:
            allowed_weeks = np.arange(0, 22)
            w_probs = seasonality[:22]

        w_probs = w_probs / w_probs.sum()
        chosen_weeks = rng.choice(allowed_weeks, size=n_orders, replace=True, p=w_probs)

        for w in chosen_weeks:
            inv_no = str(invoice_counter)
            invoice_counter += 1
            day_offset = int(rng.integers(0, 7))
            hour = int(rng.integers(8, 20))
            minute = int(rng.integers(0, 60))
            inv_dt = week_starts[int(w)] + pd.Timedelta(days=day_offset, hours=hour, minutes=minute)

            # Basket size (1 to 5 products per invoice, larger for Champions)
            max_items = 5 if arch in (0, 1) else 3
            n_items = int(rng.integers(1, max_items + 1))
            chosen_prods = rng.choice(len(products), size=n_items, replace=False, p=product_weights)

            for p_idx in chosen_prods:
                sku, desc, base_price, _ = products[int(p_idx)]
                # Introduce realistic demand trend differences across products
                if p_idx in (15, 16, 17) and w > 35:
                    qty_base = int(rng.integers(1, 4))
                elif arch == 0:
                    qty_base = int(rng.integers(3, 14))
                elif arch == 1:
                    qty_base = int(rng.integers(2, 10))
                else:
                    qty_base = int(rng.integers(1, 7))

                # Slight seasonal volume boost in Q4
                if w >= 42:
                    qty_base = int(round(qty_base * 1.25))

                rows.append(
                    {
                        "InvoiceNo": inv_no,
                        "StockCode": sku,
                        "Description": desc,
                        "Quantity": max(1, qty_base),
                        "InvoiceDate": inv_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "UnitPrice": round(float(base_price), 2),
                        "CustomerID": cust_id,
                        "Country": str(cust_country),
                    }
                )

    # Trim or pad clean rows to ~10,000 clean transactions
    clean_df = pd.DataFrame(rows)
    if len(clean_df) > 10000:
        clean_df = clean_df.sample(n=10000, random_state=seed).sort_values("InvoiceDate").reset_index(drop=True)

    # Inject deterministic dirty records (~220 rows) to verify cleaning pipeline
    dirty_rows: List[Dict[str, Any]] = []
    sample_for_dirty = clean_df.sample(n=min(220, len(clean_df)), random_state=seed + 1).to_dict("records")
    for idx, rec in enumerate(sample_for_dirty):
        r = dict(rec)
        if idx < 60:
            r["CustomerID"] = None
        elif idx < 110:
            r["Quantity"] = -abs(int(r["Quantity"]))
        elif idx < 150:
            r["UnitPrice"] = 0.0
        elif idx < 185:
            r["InvoiceNo"] = f"C{r['InvoiceNo']}"
        # Remaining ~35 rows stay exact duplicates
        dirty_rows.append(r)

    full_df = pd.concat([clean_df, pd.DataFrame(dirty_rows)], ignore_index=True)
    full_df = full_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    full_df.to_csv(out, index=False)
    return out


def resolve_dataset_source(data_dir: str | Path = "data", seed: int = 42) -> Tuple[Path, str, bool, str]:
    """Locate a local UCI dataset file or generate the deterministic synthetic dataset."""
    d_dir = Path(data_dir)
    d_dir.mkdir(parents=True, exist_ok=True)

    for candidate in UCI_DATASET_CANDIDATES:
        cand_path = d_dir / candidate
        if cand_path.exists():
            return cand_path, "UCI Online Retail Dataset (Local)", False, "GBP"

    synth_path = d_dir / "synthetic_retail.csv"
    if not synth_path.exists():
        generate_synthetic_retail_dataset(synth_path, seed=seed)

    return synth_path, "Synthetic Retail Dataset (UCI Online Retail Schema)", True, "GBP"


def load_raw_dataset(file_path: str | Path) -> pd.DataFrame:
    """Ingest CSV or XLSX dataset and verify required schema columns."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str})
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str})
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use CSV or XLSX.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df


def clean_and_preprocess(
    df: pd.DataFrame,
    dataset_source: str = "Synthetic Retail Dataset",
    is_synthetic: bool = True,
    currency: str = "GBP",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, validate, deduplicate, and engineer features on retail transaction data."""
    t0 = time.perf_counter()
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    original_count = int(len(df))
    work = df[REQUIRED_COLUMNS].copy()

    # Normalize string identifiers
    for col in ["InvoiceNo", "StockCode", "Description", "CustomerID", "Country"]:
        work[col] = work[col].astype("string").str.strip()

    # Remove rows missing mandatory identifiers or dates
    before = len(work)
    work = work.dropna(subset=["InvoiceNo", "StockCode", "InvoiceDate", "CustomerID"])
    work = work[(work["InvoiceNo"] != "") & (work["StockCode"] != "") & (work["CustomerID"] != "")]
    work = work[~work["CustomerID"].str.lower().isin(["nan", "none", "null"])]
    missing_removed = int(before - len(work))

    # Strip float '.0' artifacts from CustomerID
    work["CustomerID"] = work["CustomerID"].str.replace(r"\.0$", "", regex=True)

    # Remove cancelled invoices (InvoiceNo starting with C)
    before = len(work)
    work = work[~work["InvoiceNo"].str.upper().str.startswith("C")]
    cancelled_removed = int(before - len(work))

    # Parse dates and numeric values
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce")
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce")

    before = len(work)
    work = work.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])
    work = work[(work["Quantity"] > 0) & (work["UnitPrice"] > 0)]
    invalid_removed = int(before - len(work))

    # Clean text fields
    work["Description"] = work["Description"].fillna("Product " + work["StockCode"])
    work.loc[work["Description"] == "", "Description"] = "Product " + work["StockCode"]
    work["Country"] = work["Country"].fillna("Unknown")
    work.loc[work["Country"] == "", "Country"] = "Unknown"

    # Deduplicate line items
    before = len(work)
    work = work.drop_duplicates(
        subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]
    ).copy()
    duplicates_removed = int(before - len(work))

    # Enforce compact data types and engineer features
    work["Quantity"] = work["Quantity"].astype("int64")
    work["UnitPrice"] = work["UnitPrice"].astype("float64").round(4)
    work["TotalRevenue"] = (work["Quantity"] * work["UnitPrice"]).round(2)
    work["Year"] = work["InvoiceDate"].dt.year.astype("int32")
    work["Month"] = work["InvoiceDate"].dt.month.astype("int32")
    work["Week"] = work["InvoiceDate"].dt.isocalendar().week.astype("int32")
    work["DayOfWeek"] = work["InvoiceDate"].dt.day_name()
    work = work.sort_values("InvoiceDate").reset_index(drop=True)

    cleaned_count = int(len(work))
    duration_sec = round(time.perf_counter() - t0, 4)

    fingerprint_src = (
        f"{dataset_source}|{cleaned_count}|{round(float(work['TotalRevenue'].sum()), 2) if cleaned_count else 0}|"
        f"{work['InvoiceDate'].min() if cleaned_count else ''}|{work['InvoiceDate'].max() if cleaned_count else ''}"
    )
    dataset_fingerprint = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:16]

    stats: Dict[str, Any] = {
        "dataset_source": dataset_source,
        "is_synthetic": is_synthetic,
        "currency": currency,
        "original_records": original_count,
        "cleaned_records": cleaned_count,
        "removed_records": original_count - cleaned_count,
        "missing_key_removed": missing_removed,
        "cancelled_invoices_removed": cancelled_removed,
        "invalid_qty_or_price_removed": invalid_removed,
        "duplicates_removed": duplicates_removed,
        "unique_customers": int(work["CustomerID"].nunique()) if cleaned_count else 0,
        "unique_products": int(work["StockCode"].nunique()) if cleaned_count else 0,
        "unique_orders": int(work["InvoiceNo"].nunique()) if cleaned_count else 0,
        "unique_countries": int(work["Country"].nunique()) if cleaned_count else 0,
        "total_revenue": round(float(work["TotalRevenue"].sum()), 2) if cleaned_count else 0.0,
        "date_min": work["InvoiceDate"].min().strftime("%Y-%m-%d") if cleaned_count else None,
        "date_max": work["InvoiceDate"].max().strftime("%Y-%m-%d") if cleaned_count else None,
        "preprocessing_duration_sec": duration_sec,
        "dataset_fingerprint": dataset_fingerprint,
    }
    return work, stats


def _quantile_score(series: pd.Series, reverse: bool = False) -> pd.Series:
    """Assign 1..5 quantile scores safely even on small or tied series."""
    if series.empty:
        return pd.Series(dtype="int64")
    if series.nunique() <= 1:
        return pd.Series(3, index=series.index, dtype="int64")

    ranked = series.rank(method="first", ascending=not reverse)
    try:
        bins = pd.qcut(ranked, q=min(5, len(ranked)), labels=False, duplicates="drop")
        max_bin = int(bins.max())
        if max_bin == 0:
            return pd.Series(3, index=series.index, dtype="int64")
        # Scale smoothly to 1..5
        scaled = (bins / max_bin * 4.0).round().astype("int64") + 1
        return scaled.clip(1, 5)
    except ValueError:
        return pd.Series(3, index=series.index, dtype="int64")


def _classify_rfm_row(r: int, f: int, m: int) -> str:
    """Rule-based RFM customer segment mapping."""
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal Customers"
    if (r >= 4 and f <= 2) or (r == 3 and f == 2):
        return "Potential Loyalists"
    if r == 2 or (r == 1 and f >= 3):
        return "At-Risk Customers"
    return "Inactive Customers"


SEGMENT_ORDER = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "At-Risk Customers",
    "Inactive Customers",
]


def compute_rfm_segmentation(rfm_base_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate R, F, M scores and classify customers into 5 actionable segments."""
    if rfm_base_df.empty:
        return {
            "total_customers": 0,
            "segment_summary": [],
            "top_customers": [],
            "customers": [],
        }

    df = rfm_base_df.copy()
    df["r_score"] = _quantile_score(df["recency_days"], reverse=True)
    df["f_score"] = _quantile_score(df["frequency"], reverse=False)
    df["m_score"] = _quantile_score(df["monetary"], reverse=False)
    df["rfm_score"] = (df["r_score"] + df["f_score"] + df["m_score"]).astype(int)
    df["segment"] = [
        _classify_rfm_row(int(r), int(f), int(m))
        for r, f, m in zip(df["r_score"], df["f_score"], df["m_score"])
    ]
    df["is_repeat"] = df["frequency"] >= 2

    total_customers = int(len(df))
    total_revenue = float(df["monetary"].sum())

    grouped = (
        df.groupby("segment", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            revenue=("monetary", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            repeat_customers=("is_repeat", "sum"),
        )
    )

    summary_map = {row["segment"]: row for row in grouped.to_dict("records")}
    segment_summary: List[Dict[str, Any]] = []
    for seg in SEGMENT_ORDER:
        row = summary_map.get(seg)
        if row:
            cnt = int(row["customer_count"])
            rev = float(row["revenue"])
            rep = int(row["repeat_customers"])
            segment_summary.append(
                {
                    "segment": seg,
                    "customer_count": cnt,
                    "customer_pct": round((cnt / total_customers * 100.0) if total_customers else 0.0, 2),
                    "revenue": round(rev, 2),
                    "revenue_pct": round((rev / total_revenue * 100.0) if total_revenue > 0 else 0.0, 2),
                    "avg_recency_days": round(float(row["avg_recency_days"]), 1),
                    "avg_frequency": round(float(row["avg_frequency"]), 2),
                    "avg_monetary": round(float(row["avg_monetary"]), 2),
                    "repeat_customers": rep,
                    "repeat_rate": round((rep / cnt * 100.0) if cnt > 0 else 0.0, 2),
                }
            )
        else:
            segment_summary.append(
                {
                    "segment": seg,
                    "customer_count": 0,
                    "customer_pct": 0.0,
                    "revenue": 0.0,
                    "revenue_pct": 0.0,
                    "avg_recency_days": 0.0,
                    "avg_frequency": 0.0,
                    "avg_monetary": 0.0,
                    "repeat_customers": 0,
                    "repeat_rate": 0.0,
                }
            )

    top_customers = (
        df.sort_values(["monetary", "frequency"], ascending=[False, False])
        .head(15)[
            [
                "customer_id",
                "country",
                "segment",
                "recency_days",
                "frequency",
                "monetary",
                "total_units",
                "rfm_score",
            ]
        ]
        .to_dict("records")
    )

    return {
        "total_customers": total_customers,
        "total_revenue": round(total_revenue, 2),
        "segment_summary": segment_summary,
        "top_customers": top_customers,
        "customers": df[
            [
                "customer_id",
                "country",
                "segment",
                "recency_days",
                "frequency",
                "monetary",
                "total_units",
                "r_score",
                "f_score",
                "m_score",
                "rfm_score",
            ]
        ].to_dict("records"),
    }


def generate_recommendations(
    db: DatabaseManager, segment_summary: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, str]]:
    """Generate deterministic rule-based business and customer experience recommendations."""
    recommendations: List[Dict[str, str]] = []

    if segment_summary is None:
        rfm_df = db.get_customer_rfm_base()
        segment_summary = compute_rfm_segmentation(rfm_df)["segment_summary"]

    seg_lookup = {item["segment"]: item for item in segment_summary}

    champions = seg_lookup.get("Champions", {})
    if champions.get("customer_count", 0) > 0:
        recommendations.append(
            {
                "category": "Customer Retention",
                "target_segment": "Champions",
                "priority": "High",
                "recommendation": (
                    f"Launch VIP loyalty rewards and early-access bundles for {champions['customer_count']} "
                    f"Champions contributing {champions['revenue_pct']}% of total revenue."
                ),
            }
        )

    loyal = seg_lookup.get("Loyal Customers", {})
    if loyal.get("customer_count", 0) > 0:
        recommendations.append(
            {
                "category": "Upsell & Cross-Sell",
                "target_segment": "Loyal Customers",
                "priority": "Medium",
                "recommendation": (
                    f"Provide personalized multi-item offers to {loyal['customer_count']} Loyal Customers "
                    f"(avg {loyal['avg_frequency']} orders) to grow average order value."
                ),
            }
        )

    at_risk = seg_lookup.get("At-Risk Customers", {})
    inactive = seg_lookup.get("Inactive Customers", {})
    winback_count = at_risk.get("customer_count", 0) + inactive.get("customer_count", 0)
    if winback_count > 0:
        recommendations.append(
            {
                "category": "Re-engagement",
                "target_segment": "At-Risk & Inactive Customers",
                "priority": "High",
                "recommendation": (
                    f"Trigger automated re-engagement email incentives for {at_risk.get('customer_count', 0)} "
                    f"At-Risk (avg {at_risk.get('avg_recency_days', 0)}d recency) and "
                    f"{inactive.get('customer_count', 0)} Inactive customers."
                ),
            }
        )

    # Product demand velocity rules (last 8 weeks vs prior 8 weeks)
    prod_df = db.get_product_demand_trends()
    if not prod_df.empty:
        prod_df["tx_date"] = pd.to_datetime(prod_df["tx_date"])
        max_dt = prod_df["tx_date"].max()
        recent_start = max_dt - pd.Timedelta(weeks=8)
        prior_start = max_dt - pd.Timedelta(weeks=16)

        recent = (
            prod_df[prod_df["tx_date"] > recent_start]
            .groupby(["stock_code", "description"], as_index=False)["quantity"]
            .sum()
            .rename(columns={"quantity": "recent_units"})
        )
        prior = (
            prod_df[(prod_df["tx_date"] > prior_start) & (prod_df["tx_date"] <= recent_start)]
            .groupby(["stock_code", "description"], as_index=False)["quantity"]
            .sum()
            .rename(columns={"quantity": "prior_units"})
        )
        merged = recent.merge(prior, on=["stock_code", "description"], how="outer").fillna(0)
        merged["growth_pct"] = np.where(
            merged["prior_units"] > 0,
            (merged["recent_units"] - merged["prior_units"]) / merged["prior_units"] * 100.0,
            0.0,
        )

        high_demand = merged.sort_values("recent_units", ascending=False).head(3)
        if not high_demand.empty:
            top_names = ", ".join(
                f"{r.stock_code} ({r.description})" for r in high_demand.itertuples(index=False)
            )
            recommendations.append(
                {
                    "category": "Inventory Replenishment",
                    "target_segment": "High-Demand SKUs",
                    "priority": "High",
                    "recommendation": (
                        f"Increase safety stock and replenishment cadence for top-velocity SKUs: {top_names}."
                    ),
                }
            )

        declining = merged[(merged["prior_units"] >= 10) & (merged["growth_pct"] <= -15.0)].sort_values(
            "growth_pct"
        ).head(3)
        if not declining.empty:
            dec_names = ", ".join(
                f"{r.stock_code} ({r.growth_pct:.1f}%)" for r in declining.itertuples(index=False)
            )
            recommendations.append(
                {
                    "category": "Promotional Campaign",
                    "target_segment": "Declining-Demand SKUs",
                    "priority": "Medium",
                    "recommendation": (
                        f"Run targeted bundle discounts or clearance promotions on slowing SKUs: {dec_names}."
                    ),
                }
            )

    if not recommendations:
        recommendations.append(
            {
                "category": "Baseline Monitoring",
                "target_segment": "All Segments",
                "priority": "Low",
                "recommendation": "Continue monitoring weekly sales velocity and customer repeat purchase patterns.",
            }
        )

    return recommendations


def save_dataset_metadata(metadata: Dict[str, Any], path: str | Path = "artifacts/dataset_metadata.json") -> Path:
    """Persist dataset preprocessing metadata to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def load_dataset_metadata(path: str | Path = "artifacts/dataset_metadata.json") -> Dict[str, Any]:
    """Load dataset preprocessing metadata if available."""
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))
