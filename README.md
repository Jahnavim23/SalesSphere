# SalesSphere — Customer Experience Analytics & Sales Demand Forecasting System

- **Live Demo (Streamlit Community Cloud)**: https://salessphere-jahnavi.streamlit.app
- **GitHub Repository**: https://github.com/Jahnavim23/SalesSphere

SalesSphere is an end-to-end retail intelligence, customer segmentation, and weekly demand forecasting application built with Python, SQLite, Scikit-learn, FastAPI, Streamlit, Plotly, Boto3/Moto, and Docker.

It runs in **two seamless deployment modes**:
- **Local Full-Stack Mode (`python run.py`)**: FastAPI REST backend (`:8000`) + Streamlit dashboard (`:8501`).
- **Streamlit Community Cloud Mode (`streamlit run app.py`)**: Standalone embedded Python service layer (`services.py`) sharing the exact same SQLite database, RFM analytics, and Scikit-learn artifacts without needing a separate backend server or AWS credentials.

> **Synthetic Data & Local Benchmark Disclosure**: When the UCI Online Retail dataset is not present locally under `data/`, SalesSphere uses a deterministic synthetic retail dataset (`seed=42`, `GBP`) matching the UCI schema. All latency and runtime figures below are **local benchmark measurements** on that synthetic dataset, not real-world commercial results.

---

## 1. Business Problem & Solution
- **Problem**: Retail and e-commerce teams often rely on fragmented spreadsheets that fail to connect transaction trends, customer retention risk, and upcoming SKU inventory demand.
- **Solution**: SalesSphere consolidates cleaned order history into an indexed SQLite database, computes commercial KPIs and 5-tier RFM customer segments, trains leak-free weekly demand forecasting models, and presents actionable insights in a 4-page executive dashboard backed by a 9-endpoint REST API and simulated AWS S3 artifact storage.

---

## 2. Technology Stack
- **Data & ML**: Python 3.11 / 3.12, Pandas, NumPy, Scikit-learn (`Ridge`, `HistGradientBoostingRegressor`), Joblib, OpenPyXL
- **Database**: SQLite (`sqlite3` with WAL mode, foreign keys, 3 tables, 4 indexes)
- **Backend & Frontend**: FastAPI, Uvicorn, Pydantic, Streamlit, Plotly, Requests
- **Cloud Simulation & DevOps**: Boto3, Moto (`mock_aws`), Pytest, Docker, Docker Compose, GitHub Actions CI

---

## 3. System Architecture

```text
                       +-------------------------------------------+
                       |       Streamlit Dashboard (app.py)        |
                       |   4 Pages | Plotly Charts | CSV Export    |
                       +-------------+---------------+-------------+
                                     |               |
        Local Mode (HTTP REST)       |               |  Cloud Mode (Embedded)
                                     v               v
                  +----------------------+     +--------------------------+
                  |  FastAPI (api.py)    |     |  SalesSphereService      |
                  |  9 Endpoints (:8000) |     |  (services.py)           |
                  +----------+-----------+     +-------------+------------+
                             |                               |
                             +---------------+---------------+
                                             |
                   +-------------------------+-------------------------+
                   |                         |                         |
                   v                         v                         v
      +------------------------+  +---------------------+  +-----------------------+
      | SQLite (database.py)   |  | ML Forecaster       |  | StorageManager        |
      | 3 Tables | 4 Indexes   |  | (forecasting.py)    |  | (storage.py)          |
      | 10,000 Cleaned Records |  | Naive/Ridge/HistGBR |  | LOCAL | MOCK S3 | S3  |
      +------------------------+  +---------------------+  +-----------------------+
```

---

## 4. Four Dashboard Modules (`app.py`)
1. **Executive Dashboard**: Total revenue (`GBP`), customers, orders, average order value, repeat purchase rate, monthly/weekly sales trends, top-10 products, revenue by country, date/product filters, and rule-based business recommendations.
2. **Customer Insights**: 5-tier RFM customer segmentation distribution, segment revenue share, recency-vs-monetary scatter patterns, top customers table, and retention recommendations.
3. **Demand Forecasting**: Top-10 SKU selector, 1/2/4-week recursive horizon selector, historical + forecast Plotly chart, untouched test-period actual-vs-predicted chart, and forecast CSV download.
4. **Model Performance**: Side-by-side comparison of candidate models (`MAE`, `RMSE`, `WAPE`, training duration, inference latency), dataset record diagnostics, and storage mode status (`LOCAL`, `MOCK S3`, `LIVE AWS S3`).

---

## 5. Nine FastAPI REST Endpoints (`api.py`)
| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | Service status, DB readiness, loaded models, storage mode, table counts |
| `GET /analytics/summary` | Business KPIs, country revenue breakdown, dataset metadata |
| `GET /analytics/trends` | Weekly or monthly revenue, order count, and units sold |
| `GET /analytics/products` | Top products ranked by revenue or units sold |
| `GET /customers/segments` | RFM customer segments, summary stats, and top customers |
| `GET /products` | Product catalog and forecast-eligible top-10 SKUs |
| `GET /forecast` | Recursive 1-, 2-, or 4-week demand forecast by `product_id` |
| `GET /models/metrics` | Model comparison metrics, selected model, storage diagnostics |
| `GET /recommendations` | Rule-based retention, replenishment, and promo recommendations |

---

## 6. SQLite Database Design (`database.py`)
- **3 Normalized Tables**:
  - `Products` (`stock_code PK`, `description`, `unit_price`)
  - `Customers` (`customer_id PK`, `country`)
  - `Transactions` (`id PK`, `invoice_no`, `stock_code FK`, `customer_id FK`, `quantity`, `unit_price`, `total_revenue`, `invoice_date`, `country`, composite `UNIQUE` constraint preventing duplicate line-item imports)
- **4 Performance Indexes**: `idx_transactions_invoice_date`, `idx_transactions_stock_code`, `idx_transactions_customer_id`, `idx_transactions_country`.

---

## 7. Machine Learning & RFM Methodology
- **Forecasting (`forecasting.py`)**:
  - Weekly product aggregation across the top 10 high-history products using strict causal features (`week_of_year`, `month`, `lag_1`, `lag_2`, `lag_4`, `rolling_mean_4`, `rolling_mean_8` computed with `shift(1)`).
  - Chronological split without shuffling (`28` train weeks / `8` validation weeks / `8` untouched test weeks).
  - Compares **3 forecasting approaches**: `Naive Last-Week Baseline`, `Ridge Regression`, and `HistGradientBoostingRegressor`.
  - **Honest Evaluation**: `Ridge Regression` achieved the lowest validation MAE (`24.2977`) and was selected automatically; on the untouched Q4 holiday test period (`test_mae: 60.6278`, `test_rmse: 68.6690`, `test_wape: 47.03%`), `Naive Last-Week Baseline` had lower test error (`37.0500` MAE, `28.74%` WAPE) because a 1-year dataset lacks a prior Q4 holiday cycle during training.
- **RFM Segmentation (`analytics.py`)**:
  - Quantile-scored Recency, Frequency, and Monetary metrics mapped into **5 RFM customer segments**: `Champions`, `Loyal Customers`, `Potential Loyalists`, `At-Risk Customers`, and `Inactive Customers`.

---

## 8. Verified Project Metrics (Synthetic Dataset & Local Measurements)
- **Dataset Scale**: `10,220` raw synthetic records → `10,000` cleaned transaction records, `499` customers, `3,753` orders, `20` products
- **Architecture Coverage**: `3` database tables, `4` database indexes, `5` RFM customer segments, `3` forecasting approaches, `9` REST API endpoints, `4` interactive dashboard pages, `19` automated tests
- **Local Performance Benchmarks** ([benchmark_results.json](artifacts/benchmark_results.json)):
  - Data preprocessing: **`53.01 ms`**
  - Model training & evaluation: **`0.4119 seconds`**
  - Four-week recursive forecast latency: **`10.944 ms`**
  - Average local warm API response time: **`3.52 ms`** (range `1.82 ms` – `12.36 ms`)

---

## 9. AWS S3 Simulation vs. Live AWS Deployment (`storage.py`)
- Clearly distinguishes **`LOCAL`** (`STORAGE_BACKEND=local`), **`MOCK S3`** (`STORAGE_BACKEND=mock_s3` via `moto.mock_aws`), and **`LIVE AWS S3`** (`STORAGE_BACKEND=s3` via Boto3 credential chain).
- **Simulation Status**: Simulated S3 bucket creation, dataset/model/report uploads & downloads, SHA-256 object integrity verification, exception handling, and local filesystem fallback (`fallback_to_local=True`) are implemented and verified via Moto tests without contacting live AWS or requiring AWS credentials.
- **Live AWS Status**: No live AWS account or billable EC2/S3 resources are provisioned; EC2/S3 deployment steps are documented in [docs/aws_deployment.md](docs/aws_deployment.md).

---

## 10. Automated Testing (`tests/`)
- `tests/test_application.py` (`12` tests) + `tests/test_s3_simulation.py` (`7` Moto S3 simulation tests) = **`19` automated tests**.
- Run locally:
  ```bash
  python -m pytest -q
  ```

---

## 11. Local Installation & Execution
```bash
git clone https://github.com/Jahnavim23/SalesSphere.git
cd SalesSphere
python -m pip install -r requirements.txt
python run.py
```
- **Dashboard**: `http://localhost:8501`
- **Swagger API Docs**: `http://127.0.0.1:8000/docs`

---

## 12. Streamlit Community Cloud Deployment (Live)
- **Live Website**: https://salessphere-jahnavi.streamlit.app *(deployed & verified across all four dashboard pages)*
- **Repository**: `Jahnavim23/SalesSphere`
- **Branch**: `main`
- **Main file path**: `app.py`
- **Python version**: `3.11` (with pinned dependencies in `requirements.txt`, including `numpy==1.26.4`, `scikit-learn==1.5.2`, `pyarrow==17.0.0`, `streamlit==1.47.1`)

On Streamlit Community Cloud, `app.py` automatically uses `SalesSphereService` (`services.py`) in embedded cloud mode with the committed SQLite database (`data/salessphere.db`) and trained model (`artifacts/forecast_models.joblib`) — no FastAPI process, Docker daemon, or AWS credentials required.

---

## 13. GitHub Actions CI & Docker Configuration
- **GitHub Actions CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): Runs `python -m pytest -q` on Python `3.11` on every push and pull request to `main`.
- **Docker** ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)): Multi-container setup (`init`, `api`, `dashboard`) with non-root user, bridge network, named volumes, health checks, and configurable host ports (`API_HOST_PORT`, `UI_HOST_PORT`). Validated with `docker compose config --quiet` (live container build/run pending when Docker Desktop is started).

---

## 14. Known Limitations
- Synthetic dataset covers 52 weeks (1 annual cycle), limiting multi-year seasonality learning during Q4 holdout evaluation.
- Weekly demand forecasting targets the top 10 high-history products.
- Customer insights rely on RFM purchase behavior only (no customer sentiment or survey text exists in transaction data).
