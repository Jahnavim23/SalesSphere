"""SalesSphere Enterprise Streamlit Dashboard."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from services import SalesSphereService


API_BASE_URL = os.getenv("API_BASE_URL", "").strip().rstrip("/")
DATA_MODE = os.getenv("SALESSPHERE_DATA_MODE", "auto").strip().lower()

NAVY = "#0F2547"
TEAL = "#0D9488"
TEAL_LIGHT = "#14B8A6"
SLATE_BG = "#F8FAFC"
BORDER_COLOR = "#E2E8F0"
TEXT_MUTED = "#475569"


st.set_page_config(
    page_title="SalesSphere | Customer & Demand Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {SLATE_BG};
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }}
            section[data-testid="stSidebar"] {{
                background-color: {NAVY};
                color: #FFFFFF;
            }}
            section[data-testid="stSidebar"] * {{
                color: #F1F5F9 !important;
            }}
            section[data-testid="stSidebar"] .stRadio label {{
                padding: 0.35rem 0.25rem;
                font-weight: 500;
            }}
            .ss-header {{
                background: linear-gradient(135deg, {NAVY} 0%, #1E3A5F 60%, {TEAL} 100%);
                padding: 1.25rem 1.5rem;
                border-radius: 12px;
                color: #FFFFFF;
                margin-bottom: 1.25rem;
                box-shadow: 0 4px 12px rgba(15, 37, 71, 0.12);
            }}
            .ss-header h1 {{
                margin: 0;
                font-size: 1.75rem;
                font-weight: 700;
                letter-spacing: -0.02em;
            }}
            .ss-header p {{
                margin: 0.35rem 0 0 0;
                font-size: 0.92rem;
                color: #E2E8F0;
            }}
            .kpi-card {{
                background-color: #FFFFFF;
                border: 1px solid {BORDER_COLOR};
                border-top: 4px solid {TEAL};
                border-radius: 10px;
                padding: 1rem 1.15rem;
                box-shadow: 0 1px 4px rgba(15, 37, 71, 0.05);
                height: 100%;
            }}
            .kpi-label {{
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: {TEXT_MUTED};
                margin-bottom: 0.35rem;
            }}
            .kpi-value {{
                font-size: 1.55rem;
                font-weight: 700;
                color: {NAVY};
                line-height: 1.2;
            }}
            .kpi-sub {{
                font-size: 0.8rem;
                color: {TEAL};
                margin-top: 0.3rem;
                font-weight: 500;
            }}
            .rec-card {{
                background-color: #FFFFFF;
                border-left: 4px solid {NAVY};
                border-top: 1px solid {BORDER_COLOR};
                border-right: 1px solid {BORDER_COLOR};
                border-bottom: 1px solid {BORDER_COLOR};
                border-radius: 8px;
                padding: 0.85rem 1rem;
                margin-bottom: 0.65rem;
            }}
            .rec-badge {{
                display: inline-block;
                padding: 0.12rem 0.5rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 600;
                background-color: #CCFBF1;
                color: #0F766E;
                margin-right: 0.5rem;
            }}
            .section-title {{
                color: {NAVY};
                font-weight: 700;
                font-size: 1.12rem;
                margin: 0.75rem 0 0.5rem 0;
                border-bottom: 2px solid {BORDER_COLOR};
                padding-bottom: 0.35rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_embedded_service() -> SalesSphereService:
    """Initialize and cache shared local/cloud service layer without retraining existing artifacts."""
    return SalesSphereService()


def _dispatch_embedded(endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    svc = get_embedded_service()
    p = params or {}
    if endpoint == "/health":
        return svc.health()
    if endpoint == "/analytics/summary":
        return svc.analytics_summary(
            start_date=p.get("start_date"),
            end_date=p.get("end_date"),
            stock_code=p.get("stock_code"),
        )
    if endpoint == "/analytics/trends":
        return svc.analytics_trends(
            freq=p.get("freq", "monthly"),
            start_date=p.get("start_date"),
            end_date=p.get("end_date"),
            stock_code=p.get("stock_code"),
        )
    if endpoint == "/analytics/products":
        return svc.analytics_products(
            limit=int(p.get("limit", 10)),
            sort_by=p.get("sort_by", "revenue"),
            start_date=p.get("start_date"),
            end_date=p.get("end_date"),
        )
    if endpoint == "/customers/segments":
        return svc.customer_segments()
    if endpoint == "/products":
        return svc.list_products()
    if endpoint == "/forecast":
        code = p.get("product_id") or p.get("stock_code") or ""
        return svc.forecast_demand(product_id=code, horizon=int(p.get("horizon", 4)))
    if endpoint == "/models/metrics":
        return svc.model_metrics()
    if endpoint == "/recommendations":
        return svc.recommendations()
    raise ValueError(f"Unsupported embedded endpoint: {endpoint}")


def _effective_api_url() -> str:
    return API_BASE_URL or "http://127.0.0.1:8000"


def check_backend_health() -> Dict[str, Any]:
    """Use FastAPI backend when available locally; otherwise use embedded cloud service."""
    if DATA_MODE != "embedded":
        target = _effective_api_url()
        try:
            resp = requests.get(f"{target}/health", timeout=1.5)
            resp.raise_for_status()
            payload = resp.json()
            payload.setdefault("runtime_mode", "FastAPI REST API")
            payload["_transport"] = "http"
            return payload
        except requests.RequestException:
            pass

    payload = get_embedded_service().health()
    payload["_transport"] = "embedded"
    return payload


@st.cache_data(ttl=120, show_spinner=False)
def _cached_api_get(endpoint: str, params: Optional[Dict[str, Any]] = None, transport: str = "embedded") -> Dict[str, Any]:
    """Fetch analytics or forecast payload via FastAPI HTTP or embedded cloud service."""
    if transport == "http":
        url = f"{_effective_api_url()}{endpoint}"
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()
    return _dispatch_embedded(endpoint, params=params)


def api_get(endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Route data requests through live FastAPI HTTP or embedded cloud mode."""
    transport = st.session_state.get("ss_transport")
    if transport not in ("http", "embedded"):
        transport = "http" if (DATA_MODE != "embedded" and API_BASE_URL) else "embedded"
    return _cached_api_get(endpoint, params=params, transport=transport)


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=50, b=55),
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY, size=12),
        title_font=dict(size=15, color=NAVY),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def render_synthetic_notice(metadata: Dict[str, Any]) -> None:
    if metadata.get("is_synthetic"):
        st.info(
            f"**Dataset Notice:** Currently displaying **{metadata.get('dataset_source', 'Synthetic Retail Dataset')}** "
            f"({metadata.get('cleaned_records', 0):,} cleaned records, currency: {metadata.get('currency', 'GBP')}). "
            "Synthetic results are for engineering demonstration and do not represent live commercial performance."
        )


def render_executive_dashboard() -> None:
    products_payload = api_get("/products")
    base_summary = api_get("/analytics/summary")
    metadata = base_summary.get("dataset_metadata", {})
    currency = base_summary.get("currency", "GBP")
    base_kpis = base_summary.get("kpis", {})

    render_synthetic_notice(metadata)

    min_dt = pd.to_datetime(base_kpis.get("min_date")).date() if base_kpis.get("min_date") else None
    max_dt = pd.to_datetime(base_kpis.get("max_date")).date() if base_kpis.get("max_date") else None

    with st.expander("Filters & Granularity", expanded=True):
        fcol1, fcol2, fcol3, fcol4 = st.columns([1.2, 1.2, 1.8, 1.0])
        start_date = fcol1.date_input("Start Date", value=min_dt, min_value=min_dt, max_value=max_dt)
        end_date = fcol2.date_input("End Date", value=max_dt, min_value=min_dt, max_value=max_dt)

        product_options = {"ALL": "All Products"}
        for p in products_payload.get("products", []):
            product_options[p["stock_code"]] = f"{p['stock_code']} — {p['description']}"
        selected_sku = fcol3.selectbox(
            "Product Filter",
            options=list(product_options.keys()),
            format_func=lambda k: product_options[k],
        )
        trend_freq = fcol4.selectbox("Trend Frequency", options=["monthly", "weekly"], format_func=str.title)

    if start_date and end_date and start_date > end_date:
        st.warning("Start Date cannot be after End Date. Please adjust your filter range.")
        return

    filter_params = {
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "stock_code": None if selected_sku == "ALL" else selected_sku,
    }

    summary = api_get("/analytics/summary", params=filter_params)
    trends_data = api_get("/analytics/trends", params={**filter_params, "freq": trend_freq})
    top_rev = api_get(
        "/analytics/products",
        params={
            "limit": 10,
            "sort_by": "revenue",
            "start_date": filter_params["start_date"],
            "end_date": filter_params["end_date"],
        },
    )
    recs_data = api_get("/recommendations")

    kpis = summary.get("kpis", {})
    if kpis.get("total_orders", 0) == 0:
        st.warning("No transactions match the selected filters.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            f"Total Revenue ({currency})",
            f"£{kpis['total_revenue']:,.2f}",
            f"MoM Growth: {kpis['monthly_revenue_growth']:+.2f}%",
        )
    with c2:
        render_kpi_card(
            "Total Customers",
            f"{kpis['total_customers']:,}",
            f"ARPC: £{kpis['average_revenue_per_customer']:,.2f}",
        )
    with c3:
        render_kpi_card(
            "Total Orders",
            f"{kpis['total_orders']:,}",
            f"Units Sold: {kpis['total_units_sold']:,}",
        )
    with c4:
        render_kpi_card(
            "Avg Order Value",
            f"£{kpis['average_order_value']:,.2f}",
            f"Line Items: {kpis['total_line_items']:,}",
        )
    with c5:
        render_kpi_card(
            "Repeat Purchase Rate",
            f"{kpis['repeat_purchase_rate']:.1f}%",
            "2+ distinct orders",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.4, 1.0])
    trends_df = pd.DataFrame(trends_data.get("trends", []))
    with col_left:
        if not trends_df.empty:
            fig_trend = px.area(
                trends_df,
                x="period_start",
                y="revenue",
                title=f"{trend_freq.title()} Revenue Trend ({currency})",
                labels={"period_start": "Period", "revenue": f"Revenue ({currency})"},
                color_discrete_sequence=[TEAL],
            )
            fig_trend.update_traces(line=dict(width=2.5, color=NAVY), fillcolor="rgba(13, 148, 136, 0.16)")
            st.plotly_chart(style_plotly(fig_trend), use_container_width=True)
        else:
            st.info("No trend data available.")

    country_df = pd.DataFrame(summary.get("revenue_by_country", []))
    with col_right:
        if not country_df.empty:
            fig_country = px.bar(
                country_df.head(10).sort_values("revenue", ascending=True),
                x="revenue",
                y="country",
                orientation="h",
                title=f"Revenue by Country ({currency})",
                labels={"revenue": f"Revenue ({currency})", "country": "Country"},
                color_discrete_sequence=[NAVY],
            )
            st.plotly_chart(style_plotly(fig_country), use_container_width=True)
        else:
            st.info("No country breakdown available.")

    col_p1, col_p2 = st.columns([1.25, 1.0])
    top_df = pd.DataFrame(top_rev.get("products", []))
    with col_p1:
        if not top_df.empty:
            fig_prod = px.bar(
                top_df.sort_values("revenue", ascending=True),
                x="revenue",
                y="description",
                orientation="h",
                title="Top 10 Products by Revenue",
                labels={"revenue": f"Revenue ({currency})", "description": "Product"},
                color="units_sold",
                color_continuous_scale=["#99F6E4", TEAL, NAVY],
            )
            st.plotly_chart(style_plotly(fig_prod, height=390), use_container_width=True)
        else:
            st.info("No product ranking available.")

    with col_p2:
        st.markdown('<div class="section-title">Business Recommendations</div>', unsafe_allow_html=True)
        for rec in recs_data.get("recommendations", []):
            st.markdown(
                f"""
                <div class="rec-card">
                    <span class="rec-badge">{rec['category']} · {rec['priority']}</span>
                    <strong style="color:{NAVY};">{rec['target_segment']}</strong>
                    <div style="margin-top:0.3rem; color:#334155; font-size:0.9rem;">
                        {rec['recommendation']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_customer_insights() -> None:
    seg_data = api_get("/customers/segments")
    recs_data = api_get("/recommendations")
    summary_df = pd.DataFrame(seg_data.get("segment_summary", []))
    top_cust_df = pd.DataFrame(seg_data.get("top_customers", []))

    if summary_df.empty:
        st.info("No customer segmentation records available.")
        return

    seg_lookup = {row["segment"]: row for row in seg_data["segment_summary"]}
    champions = seg_lookup.get("Champions", {})
    loyal = seg_lookup.get("Loyal Customers", {})
    at_risk = seg_lookup.get("At-Risk Customers", {})
    inactive = seg_lookup.get("Inactive Customers", {})

    total_cust = seg_data.get("total_customers", 0)
    total_repeat = int(summary_df["repeat_customers"].sum())
    repeat_pct = (total_repeat / total_cust * 100.0) if total_cust else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "High-Value Champions",
            f"{champions.get('customer_count', 0):,}",
            f"{champions.get('revenue_pct', 0.0):.1f}% of revenue",
        )
    with c2:
        render_kpi_card(
            "Loyal Customers",
            f"{loyal.get('customer_count', 0):,}",
            f"Avg Frequency: {loyal.get('avg_frequency', 0.0):.1f} orders",
        )
    with c3:
        render_kpi_card(
            "Repeat Customers",
            f"{total_repeat:,}",
            f"{repeat_pct:.1f}% of customer base",
        )
    with c4:
        render_kpi_card(
            "At-Risk & Inactive",
            f"{at_risk.get('customer_count', 0) + inactive.get('customer_count', 0):,}",
            f"At-Risk: {at_risk.get('customer_count', 0)} | Inactive: {inactive.get('customer_count', 0)}",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_dist = px.bar(
            summary_df,
            x="segment",
            y="customer_count",
            color="segment",
            title="RFM Customer Segment Distribution",
            labels={"segment": "Segment", "customer_count": "Customers"},
            color_discrete_sequence=[NAVY, TEAL, TEAL_LIGHT, "#F59E0B", "#94A3B8"],
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_dist), use_container_width=True)

    with col2:
        fig_rev = px.pie(
            summary_df,
            names="segment",
            values="revenue",
            hole=0.45,
            title="Revenue Contribution by Segment",
            color_discrete_sequence=[NAVY, TEAL, TEAL_LIGHT, "#F59E0B", "#94A3B8"],
        )
        st.plotly_chart(style_plotly(fig_rev), use_container_width=True)

    col3, col4 = st.columns([1.15, 1.0])
    with col3:
        fig_beh = px.scatter(
            summary_df,
            x="avg_recency_days",
            y="avg_monetary",
            size="customer_count",
            color="segment",
            title="Customer Purchasing Patterns (Recency vs Avg Monetary)",
            labels={
                "avg_recency_days": "Average Recency (Days Since Last Order)",
                "avg_monetary": "Average Monetary Spend (£)",
            },
            color_discrete_sequence=[NAVY, TEAL, TEAL_LIGHT, "#F59E0B", "#94A3B8"],
        )
        st.plotly_chart(style_plotly(fig_beh), use_container_width=True)

    with col4:
        st.markdown('<div class="section-title">Segment-Specific Recommendations</div>', unsafe_allow_html=True)
        for rec in recs_data.get("recommendations", []):
            st.markdown(
                f"""
                <div class="rec-card">
                    <span class="rec-badge">{rec['target_segment']}</span>
                    <strong style="color:{NAVY};">{rec['category']}</strong>
                    <div style="margin-top:0.3rem; color:#334155; font-size:0.9rem;">
                        {rec['recommendation']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">Segment Breakdown & Top High-Value Customers</div>', unsafe_allow_html=True)
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
    with tcol2:
        st.dataframe(top_cust_df, use_container_width=True, hide_index=True)


def render_demand_forecasting() -> None:
    products_payload = api_get("/products")
    forecastable = products_payload.get("forecastable_products", [])
    if not forecastable:
        st.warning("No trained forecasting products available. Run setup_project.py first.")
        return

    prod_map = {p["stock_code"]: f"{p['stock_code']} — {p['description']}" for p in forecastable}

    col_sel1, col_sel2 = st.columns([2.0, 1.0])
    selected_code = col_sel1.selectbox(
        "Select Product (Top 10 High-History SKUs)",
        options=list(prod_map.keys()),
        format_func=lambda k: prod_map[k],
    )
    horizon = col_sel2.selectbox(
        "Forecast Horizon",
        options=[1, 2, 4],
        index=2,
        format_func=lambda w: f"{w} Week{'s' if w > 1 else ''}",
    )

    with st.spinner("Generating recursive demand forecast..."):
        fc = api_get("/forecast", params={"product_id": selected_code, "horizon": horizon})

    hist_df = pd.DataFrame(fc.get("historical", []))
    fut_df = pd.DataFrame(fc.get("forecast", []))
    avp_df = pd.DataFrame(fc.get("actual_vs_predicted", []))

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            f"Predicted Units ({horizon}W)",
            f"{fc['total_predicted_units']:,.1f}",
            f"Product: {fc['stock_code']}",
        )
    with k2:
        avg_hist = float(hist_df["units_sold"].mean()) if not hist_df.empty else 0.0
        render_kpi_card("Historical Weekly Avg", f"{avg_hist:,.1f}", f"{len(hist_df)} observed weeks")
    with k3:
        render_kpi_card("Active Model", fc["selected_model"], "Selected on validation MAE")
    with k4:
        render_kpi_card("Prediction Latency", f"{fc['prediction_latency_ms']:.2f} ms", "Recursive inference")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    fig_fc = go.Figure()
    if not hist_df.empty:
        fig_fc.add_trace(
            go.Scatter(
                x=hist_df["week_start"],
                y=hist_df["units_sold"],
                mode="lines+markers",
                name="Historical Units Sold",
                line=dict(color=NAVY, width=2.2),
                marker=dict(size=5),
            )
        )
    if not fut_df.empty and not hist_df.empty:
        connect_x = [hist_df["week_start"].iloc[-1]] + fut_df["week_start"].tolist()
        connect_y = [hist_df["units_sold"].iloc[-1]] + fut_df["predicted_units"].tolist()
        fig_fc.add_trace(
            go.Scatter(
                x=connect_x,
                y=connect_y,
                mode="lines+markers",
                name=f"Forecast ({horizon}-Week Horizon)",
                line=dict(color=TEAL, width=3, dash="dash"),
                marker=dict(size=8, symbol="diamond"),
            )
        )
    fig_fc.update_layout(
        title=f"Weekly Demand History & {horizon}-Week Forecast — {fc['description']}",
        xaxis_title="Week Start",
        yaxis_title="Units Sold",
    )
    st.plotly_chart(style_plotly(fig_fc, height=390), use_container_width=True)

    col_b1, col_b2 = st.columns([1.2, 1.0])
    with col_b1:
        if not avp_df.empty:
            fig_avp = go.Figure()
            fig_avp.add_trace(
                go.Scatter(
                    x=avp_df["week_start"],
                    y=avp_df["actual_units"],
                    mode="lines+markers",
                    name="Actual (Test Period)",
                    line=dict(color=NAVY, width=2.5),
                )
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=avp_df["week_start"],
                    y=avp_df["predicted_units"],
                    mode="lines+markers",
                    name="Predicted (Test Period)",
                    line=dict(color=TEAL, width=2.5, dash="dot"),
                )
            )
            fig_avp.update_layout(
                title="Untouched Test Period: Actual vs. Predicted Units",
                xaxis_title="Week Start",
                yaxis_title="Units Sold",
            )
            st.plotly_chart(style_plotly(fig_avp, height=340), use_container_width=True)
        else:
            st.info("No test comparison series available for this product.")

    with col_b2:
        st.markdown('<div class="section-title">Forecast Output & Export</div>', unsafe_allow_html=True)
        if not fut_df.empty:
            export_df = fut_df.copy()
            export_df.insert(0, "stock_code", fc["stock_code"])
            export_df.insert(1, "description", fc["description"])
            export_df["model"] = fc["selected_model"]
            st.dataframe(export_df, use_container_width=True, hide_index=True)

            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Forecast CSV",
                data=csv_bytes,
                file_name=f"salessphere_forecast_{selected_code}_{horizon}w.csv",
                mime="text/csv",
                type="primary",
            )


def render_model_performance() -> None:
    payload = api_get("/models/metrics")
    metrics = payload.get("metrics", {})
    metadata = payload.get("dataset_metadata", {})
    storage = payload.get("storage_status", {})

    sel = metrics.get("selected_model_metrics", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Selected Model", metrics.get("selected_model", "N/A"), metrics.get("selection_criterion", ""))
    with c2:
        render_kpi_card("Test MAE", f"{sel.get('test_mae', 0.0):.3f}", f"Val MAE: {sel.get('val_mae', 0.0):.3f}")
    with c3:
        render_kpi_card("Test RMSE", f"{sel.get('test_rmse', 0.0):.3f}", f"Val RMSE: {sel.get('val_rmse', 0.0):.3f}")
    with c4:
        render_kpi_card("Test WAPE", f"{sel.get('test_wape', 0.0):.2f}%", "Untouched test window")
    with c5:
        render_kpi_card(
            "Training Duration",
            f"{metrics.get('total_training_duration_sec', 0.0):.3f} s",
            f"Pred Latency: {sel.get('prediction_latency_ms', 0.0):.3f} ms",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    comp_df = pd.DataFrame(metrics.get("model_comparison", []))
    if not comp_df.empty:
        col_m1, col_m2 = st.columns([1.3, 1.0])
        with col_m1:
            st.markdown('<div class="section-title">Model Comparison (Validation & Untouched Test)</div>', unsafe_allow_html=True)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        with col_m2:
            melted = comp_df.melt(
                id_vars=["model_name"],
                value_vars=["test_mae", "test_rmse"],
                var_name="Metric",
                value_name="Error (Units)",
            )
            fig_cmp = px.bar(
                melted,
                x="model_name",
                y="Error (Units)",
                color="Metric",
                barmode="group",
                title="Test Error Comparison Across Candidate Models",
                color_discrete_sequence=[NAVY, TEAL],
            )
            st.plotly_chart(style_plotly(fig_cmp, height=320), use_container_width=True)

    st.markdown('<div class="section-title">Dataset & Storage Diagnostics</div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.json(
            {
                "dataset_source": metadata.get("dataset_source", "Unknown"),
                "is_synthetic": metadata.get("is_synthetic", True),
                "original_records": metadata.get("original_records", 0),
                "cleaned_records": metadata.get("cleaned_records", 0),
                "removed_records": metadata.get("removed_records", 0),
                "unique_customers": metadata.get("unique_customers", 0),
                "unique_products": metadata.get("unique_products", 0),
                "date_range": f"{metadata.get('date_min')} to {metadata.get('date_max')}",
                "split_sizes": metrics.get("split_sizes", {}),
            }
        )
    with d2:
        st.json(storage)


def main() -> None:
    inject_custom_css()

    with st.sidebar:
        st.markdown("## SalesSphere")
        st.caption("Customer Experience & Demand Forecasting")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            [
                "Executive Dashboard",
                "Customer Insights",
                "Demand Forecasting",
                "Model Performance",
            ],
        )
        st.markdown("---")
        health = check_backend_health()
        transport = health.get("_transport", "embedded")
        if health.get("status") == "ok":
            st.success(f"Service Status: Online")
            st.caption(f"Runtime: {health.get('runtime_mode', 'Embedded Cloud Service')}")
            st.caption(f"Storage Mode: {health.get('storage_mode', health.get('storage_backend', 'local').upper())}")
            counts = health.get("table_counts", {})
            st.caption(
                f"Records: {counts.get('transactions', 0):,} tx | "
                f"{counts.get('customers', 0):,} cust | {counts.get('products', 0)} SKUs"
            )
        else:
            st.warning("Service Status: Initializing / Degraded")

    st.markdown(
        f"""
        <div class="ss-header">
            <h1>SalesSphere — {page}</h1>
            <p>Cloud-Based Customer Experience Analytics & Weekly Product Demand Forecasting</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        st.session_state["ss_transport"] = transport
        if page == "Executive Dashboard":
            render_executive_dashboard()
        elif page == "Customer Insights":
            render_customer_insights()
        elif page == "Demand Forecasting":
            render_demand_forecasting()
        elif page == "Model Performance":
            render_model_performance()
    except requests.RequestException as exc:
        st.error(f"Backend request failed: {exc}")
    except Exception as exc:
        st.error(f"Unexpected dashboard error: {exc}")


if __name__ == "__main__":
    main()
