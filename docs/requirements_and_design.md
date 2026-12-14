# SalesSphere — Requirements & Low-Level Design (LLD)

## 1. Business Requirements
Retail and e-commerce teams need unified visibility into sales performance, customer retention behavior, and short-term product demand so they can allocate marketing spend, prevent customer churn, and optimize inventory replenishment without relying on manual spreadsheets or expensive external AI APIs.

**Key Business Objectives:**
- Consolidate historical retail transactions into an indexed relational store.
- Track core commercial KPIs (revenue, orders, AOV, repeat purchase rate, monthly growth).
- Segment customers objectively via RFM (Recency, Frequency, Monetary) scoring and map segments to deterministic action plans.
- Forecast weekly SKU-level demand across 1-, 2-, and 4-week horizons using leak-free time-series ML models.
- Support seamless transition between local storage and private AWS S3 artifact storage.

---

## 2. Functional Requirements
- **FR-1 Dataset Ingestion & Cleaning**: Ingest CSV/XLSX retail datasets (local UCI Online Retail or deterministic synthetic retail dataset), validate schema, remove missing customer keys, cancelled invoices (`C*`), non-positive quantities/prices, and duplicate line items; compute `TotalRevenue` and calendar features.
- **FR-2 SQLite Persistence**: Store normalized `Products`, `Customers`, and `Transactions` tables with indexes on `invoice_date`, `stock_code`, `customer_id`, and `country`; prevent duplicate transaction imports.
- **FR-3 Sales Analytics**: Calculate KPIs, weekly/monthly trends, top-10 products by revenue/units, and country revenue with date and product filters.
- **FR-4 Customer Experience Analytics**: Compute RFM scores and classify customers into `Champions`, `Loyal Customers`, `Potential Loyalists`, `At-Risk Customers`, and `Inactive Customers`, plus rule-based retention/merchandising recommendations. (Note: no sentiment or CSAT claims are made since transaction data contains no customer feedback.)
- **FR-5 Demand Forecasting**: Engineer causal lag/rolling features (`week_of_year`, `month`, `lag_1`, `lag_2`, `lag_4`, `rolling_mean_4`, `rolling_mean_8`), compare Naive Last-Week Baseline, Ridge Regression, and HistGradientBoostingRegressor on chronological train/validation/test splits, select by validation MAE, and serve recursive 1/2/4-week forecasts.
- **FR-6 REST API & Dashboard**: Expose 9 FastAPI endpoints (`/health`, `/analytics/summary`, `/analytics/trends`, `/analytics/products`, `/customers/segments`, `/products`, `/forecast`, `/models/metrics`, `/recommendations`) consumed by a 4-page Streamlit + Plotly dashboard.
- **FR-7 Cloud & Containerization**: Support `local` and `s3` storage backends via `StorageManager`, plus Dockerfile, Docker Compose, and GitHub Actions CI.

---

## 3. Non-Functional Requirements
- **Performance**: Warm API latency < 500 ms, forecast latency < 1 s, cached dashboard load < 2 s, sample dataset training < 30 s.
- **Reliability & Security**: Graceful empty/zero-division handling, Pydantic input validation, non-root Docker execution, standard AWS credential provider chain (no hardcoded secrets).
- **Maintainability**: Modular Python architecture, single-command initialization/launch (`setup_project.py`, `run.py`), and automated Pytest suite.

---

## 4. Software Development Life Cycle (SDLC) & Agile Backlog
SalesSphere was executed following an iterative **Agile SDLC** across five incremental sprints:

| Sprint | Focus | Deliverables | Status |
| :--- | :--- | :--- | :--- |
| Sprint 1 | Foundation & Data Engineering | Schema validation, synthetic/UCI ingestion, cleaning, SQLite schema & indexes | Completed |
| Sprint 2 | Analytics & Customer Insights | SQL KPI queries, RFM scoring, 5-segment classifier, rule engine | Completed |
| Sprint 3 | ML Demand Forecasting | Causal lag/rolling features, chronological split, 3-model benchmark, Joblib persistence | Completed |
| Sprint 4 | Backend API & Enterprise UI | FastAPI 9 endpoints, lifespan model loading, 4-page Navy/Teal Streamlit UI | Completed |
| Sprint 5 | Cloud, DevOps & QA | `StorageManager` (local/S3), Dockerfile/Compose, GitHub Actions CI, Pytest & benchmarks | Completed |

---

## 5. Low-Level Design (LLD)

### 5.1 Module Architecture
- `analytics.py`: `generate_synthetic_retail_dataset`, `resolve_dataset_source`, `load_raw_dataset`, `clean_and_preprocess`, `compute_rfm_segmentation`, `generate_recommendations`.
- `database.py`: `DatabaseManager` with context-managed SQLite WAL connections, batch upsert/insert (`INSERT OR IGNORE`), and indexed SQL aggregations.
- `forecasting.py`: `select_top_products`, `build_weekly_series_for_products`, `create_lag_features`, `chronological_split`, `train_and_evaluate_models`, `ForecasterService`.
- `storage.py`: `StorageManager` supporting local disk and Boto3 S3 uploads/downloads with structured error handling.
- `api.py`: `create_app()` FastAPI factory loading `ForecasterService` once during lifespan startup and caching read-only analytics responses.
- `app.py`: Streamlit multi-page UI with `@st.cache_data` HTTP client helpers.

### 5.2 Database Schema (SQLite)
```sql
Products (
    stock_code TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    unit_price REAL NOT NULL CHECK (unit_price > 0)
)

Customers (
    customer_id TEXT PRIMARY KEY,
    country TEXT NOT NULL
)

Transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_no TEXT NOT NULL,
    stock_code TEXT NOT NULL REFERENCES Products(stock_code),
    customer_id TEXT NOT NULL REFERENCES Customers(customer_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price REAL NOT NULL CHECK (unit_price > 0),
    total_revenue REAL NOT NULL CHECK (total_revenue >= 0),
    invoice_date TEXT NOT NULL,
    country TEXT NOT NULL,
    UNIQUE (invoice_no, stock_code, customer_id, invoice_date, quantity, unit_price)
)
```
Indexes: `idx_transactions_invoice_date`, `idx_transactions_stock_code`, `idx_transactions_customer_id`, `idx_transactions_country`.

### 5.3 API Design
| Method & Path | Query Parameters | Response Payload |
| :--- | :--- | :--- |
| `GET /health` | — | Service health, DB readiness, model load status, table counts |
| `GET /analytics/summary` | `start_date`, `end_date`, `stock_code` | KPIs, revenue by country, dataset metadata |
| `GET /analytics/trends` | `freq` (`monthly`\|`weekly`), `start_date`, `end_date`, `stock_code` | Period revenue, orders, units sold |
| `GET /analytics/products` | `limit`, `sort_by` (`revenue`\|`units`), `start_date`, `end_date` | Ranked top products |
| `GET /customers/segments` | — | RFM segment summary and top customers |
| `GET /products` | — | Catalog and list of forecastable top-10 SKUs |
| `GET /forecast` | `product_id`, `horizon` (`1`\|`2`\|`4`) | Historical series, recursive forecast, test actual-vs-predicted |
| `GET /models/metrics` | — | Candidate comparison, selected model metrics, storage diagnostics |
| `GET /recommendations` | — | Rule-based retention, replenishment, and promo recommendations |

---

## 6. Test Scenarios & Risk Mitigation
- **Test Scenarios**: Covered by 12 Pytest cases in `tests/test_application.py` verifying CSV/XLSX schema checks, dirty record removal, SQLite duplicate prevention, empty-DB zero-division safety, RFM segmentation, strict causal lag computation (leakage test), chronological split ordering, nonnegative recursive forecasts, API validation errors (`422`/`404`), and mocked S3 uploads/permission errors.
- **Risk Mitigation**:
  - *Time-series data leakage*: Features use `shift(1)` before rolling windows; splits partition strictly by `week_start`.
  - *Cold-start or missing AWS credentials*: `STORAGE_BACKEND=local` works completely offline; S3 errors raise `StorageError` cleanly without crashing startup.
  - *Repeated preprocessing/training overhead*: Processed cache, dataset fingerprint check, and FastAPI startup model loading eliminate redundant work.
