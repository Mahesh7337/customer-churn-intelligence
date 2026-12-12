---
title: Customer Churn Intelligence
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Customer Churn Prediction & Retention Intelligence Platform

End-to-end churn prediction, explainable AI (SHAP), behavioural segmentation (K-Means), rule-based retention recommendations, prediction audit history, and model drift monitoring built with **FastAPI**, **Streamlit**, **PostgreSQL / SQLite**, and **scikit-learn / XGBoost / LightGBM**.

---

## Key Features

- **Data Ingestion & Quality Audit (`ml/data.py`, `backend/scripts/ingest.py`):** CSV schema & type validation, `TotalCharges` cleaning, duplicate customer ID detection, idempotent SQLAlchemy upserts, and PostgreSQL / SQLite portability via Alembic (`0001_initial_schema`).
- **Exploratory Data Analysis & Preprocessing (`ml/eda.py`, `ml/features.py`, `ml/preprocess.py`):** Leak-free feature engineering (`tenure_group`, `avg_monthly_spend`, `addon_count`, `charges_per_service`, `contract_months`), interactive EDA charts, correlation analysis, and SHA-256 cached EDA endpoints.
- **ML Training, Calibration & Serving (`ml/train.py`, `ml/evaluate.py`, `ml/predict.py`):** Stratified 80/20 split, 5-fold CV + `RandomizedSearchCV` across Logistic Regression, Random Forest, XGBoost, and LightGBM, sigmoid calibration (`CalibratedClassifierCV`), explicit `classes_` resolution, and SHA-256 artifact verification for single and batch CSV predictions.
- **SHAP Explainability (`ml/explain.py`):** `LinearExplainer` / `TreeExplainer` over pre-calibration pipelines, grouping one-hot features to human-readable drivers, global beeswarm/importance/dependence artifacts, and cached per-prediction local waterfall explanations.
- **Customer Segmentation (`ml/segment.py`):** Reproducible K-Means (`random_seed=42`) evaluating `k=2..8` (Elbow inertia, Silhouette score, multi-seed ARI stability) with `customerID`, `Churn`, demographics, and model probabilities strictly excluded; 2D PCA scatter, cluster profiling, and Value × Risk matrix.
- **Retention Recommendation Engine (`ml/recommend.py`):** Safe declarative rule evaluation (`config/rules.yaml`, `R01–R07`, no `eval`), configurable `Low` / `Medium` / `High` probability thresholds, cluster & SHAP driver alignment, priority ranking (`probability × monthly_charges`), workflow state transitions, and advisory disclaimers.
- **Prediction History & Model Monitoring (`ml/monitor.py`):** Immutable prediction audit log with SQL filtering/pagination/detail snapshots (`pred.input`), filtered CSV export with formula sanitization, saved CV/OOF/Test benchmarks, dataset/batch quality tracking, Population Stability Index (PSI) drift checks against `baseline_stats.json`, and factual system alerts.

---

## Technology Stack

- **Backend & API:** Python 3.12, FastAPI `0.168.0`, Uvicorn, Pydantic v2 / `pydantic-settings`, SQLAlchemy `2.1.10`, Alembic `1.20.1`, Psycopg 3
- **Machine Learning & Explainability:** scikit-learn `1.10.0`, XGBoost `3.4.1`, LightGBM `4.7.0`, SHAP `0.54.1`, Pandas `3.1.2`, PyArrow `26.0.1`, Joblib
- **Frontend:** Streamlit `1.68.0` (`toolbarMode = "viewer"`), Plotly `7.2.0`, pooled `httpx` client with `st.cache_data` / `st.cache_resource`
- **Containerization & QA:** Docker Compose (PostgreSQL 17 Alpine, FastAPI, Streamlit), Pytest `9.2.0`, Ruff `0.17.7`

---

## Project Architecture

```text
├── config/                    # features.yaml, training.yaml, rules.yaml, config.yaml
├── ml/                        # data, features, preprocess, eda, models, evaluate, train, predict, explain, segment, recommend, monitor
├── backend/
│   ├── alembic/               # DB migrations (0001_initial_schema)
│   ├── app/
│   │   ├── api/v1/            # health, datasets, dashboard, customers, models, predictions, explain, segments, recommendations, monitoring
│   │   ├── core/              # Settings, constant-time X-API-Key auth, security headers, logging, error envelopes
│   │   ├── db/                # SQLAlchemy ORM models and session factory
│   │   ├── repositories/      # Parameterized ORM queries
│   │   ├── schemas/           # Strict Pydantic request/response schemas
│   │   └── services/          # Business logic and pipeline/artifact caches
│   ├── scripts/               # ingest.py, score_all.py
│   └── Dockerfile
├── frontend/
│   ├── assets/styles.css      # Navy/white/blue responsive theme
│   ├── charts/                # Responsive Plotly theme & chart builders
│   ├── components/            # KPI cards, chart cards, CSV sanitizer, headers, empty states
│   ├── views/                 # 11 analyst views (Overview .. Settings)
│   └── Dockerfile
├── .streamlit/config.toml     # Shared theme & viewer toolbarMode (hides Deploy button)
├── docker-compose.yml         # PostgreSQL 17 + API + Streamlit production stack
└── tests/                     # Unit, API, model, integration, and frontend AppTest suites
```

---

## Dataset & Model Results (IBM Telco Customer Churn)

- **Dataset:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7,043` rows · `5,174` retained / `1,869` churned · `26.54%` churn rate · avg monthly charges `$64.76`). *Note: Static cross-sectional snapshot with no forward time horizon; outputs describe statistical risk patterns, not causal proof.*

| Model | CV PR-AUC (mean ± std) | CV Recall | Test PR-AUC | Test ROC-AUC | Test Recall | Test Precision | Test F1 | Test Accuracy | Test Brier | Threshold | Train Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression** *(Selected)* | **0.6527 ± 0.0350** | **0.8007** | 0.6632 | 0.8432 | 0.7326 | 0.5352 | 0.6185 | 0.7601 | 0.1368 | 0.32 | **3.91s** |
| Random Forest | 0.6573 ± 0.0413 | 0.7759 | 0.6598 | 0.8438 | 0.7299 | 0.5538 | 0.6298 | 0.7722 | 0.1366 | 0.32 | 28.65s |
| XGBoost | 0.6577 ± 0.0392 | 0.7933 | 0.6651 | 0.8466 | 0.7032 | 0.5632 | 0.6254 | 0.7764 | 0.1354 | 0.35 | 48.43s |
| LightGBM | 0.6518 ± 0.0353 | 0.7766 | 0.6639 | 0.8467 | 0.7513 | 0.5352 | 0.6251 | 0.7608 | 0.1359 | 0.31 | 9.99s |
| Majority Baseline | 0.2654 | 0.0000 | 0.2654 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.7346 | — | 0.50 | — |

- **Segmentation (`7,043` customers):** `k = 2` (`silhouette = 0.3059`, multi-seed ARI `0.9997`) — Cluster 1 (`2,375` customers, `33.72%`, avg tenure `56.22` mo, avg monthly `$88.88`, observed churn `14.74%`) and Cluster 2 (`4,668` customers, `66.28%`, avg tenure `20.24` mo, avg monthly `$52.49`, observed churn `32.54%`).
- **Retention Queue (`5,174` active non-churned subscribers):** `1,277` Medium/High risk queued (`264` High Risk, `1,013` Medium Risk), `3,897` Low Risk skipped by default, `3,813` advisory actions across `$95,921.20` monthly revenue in scope.

---

## Local Installation & Windows Setup

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   cd "c:\Users\Mahesh\OneDrive\Documents\Sem 3\Customer Churn Intelligence"
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env`: for local SQLite development set `DATABASE_URL=sqlite:///./churn_dev.db`; for PostgreSQL or `ENVIRONMENT=Production`, generate distinct 32+ character `API_KEY` and `ADMIN_API_KEY` values:
   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
3. **Initialize database, ingest CSV, train models, and store baseline scores:**
   ```powershell
   alembic -c backend/alembic.ini upgrade head
   python backend/scripts/ingest.py
   python -m ml.train
   python backend/scripts/score_all.py
   ```
4. **Run FastAPI backend & Streamlit frontend:**
   ```powershell
   # Terminal 1: FastAPI API
   uvicorn backend.app.main:app --reload --port 8000

   # Terminal 2: Streamlit UI
   streamlit run frontend/app.py --server.port 8501
   ```
   - **Streamlit UI:** `http://localhost:8501`
   - **API Documentation (Swagger UI, enabled in `Development`):** `http://localhost:8000/docs` *(disabled automatically when `ENVIRONMENT=Production` unless `ENABLE_API_DOCS=true`)*

---

## Production Docker & Hugging Face Spaces Setup

### Option A: Single-Container Hugging Face Spaces (`sdk: docker`, port `7860`)

The root `Dockerfile`, `deploy/nginx/nginx.conf`, `deploy/start-hf.sh`, and `backend/scripts/bootstrap.py` run **Nginx** (port `7860`), **FastAPI** (`127.0.0.1:8000`), and **Streamlit** (`127.0.0.1:8501`) inside one container backed by an **external PostgreSQL database** (e.g., Supabase, Neon, RDS, or Render Postgres):

- Nginx proxies `/api/*` to FastAPI and `/` + `/_stcore/stream` (WebSockets) to Streamlit on port `7860`.
- Streamlit communicates internally with FastAPI via `API_BASE_URL=http://127.0.0.1:8000/api/v1`.
- On startup, `deploy/start-hf.sh` enforces non-SQLite external `DATABASE_URL` (when `REQUIRE_EXTERNAL_DB=true`), runs `alembic -c backend/alembic.ini upgrade head`, and runs `python -m backend.scripts.bootstrap` to idempotently ingest data, verify/register trained model SHA-256 checksums, seed baseline scores, register segmentation, and initialize retention rules/actions only if the tables are empty.

**Required Hugging Face Space Secrets / Variables:**

- `DATABASE_URL` (Secret): `postgresql+psycopg://<user>:<password>@<host>:5432/<dbname>?sslmode=require` (standard `postgres://` and `postgresql://` URIs are automatically normalized to `postgresql+psycopg://`)
- `API_KEY` (Secret): `>= 16`-character non-placeholder key (distinct from `ADMIN_API_KEY`)
- `ADMIN_API_KEY` (Secret): `>= 16`-character non-placeholder admin key
- `ENVIRONMENT` (Variable): `Production`
- `CORS_ORIGINS` (Variable): `https://<your-space>.hf.space`
- `REQUIRE_EXTERNAL_DB` (Variable, default `true` in `Dockerfile`): prevents ephemeral local SQLite use

### Option B: Multi-Container Docker Compose (`postgres:17-alpine` + API + UI)

1. Create `.env` from `.env.example` with `ENVIRONMENT=Production`, strong `POSTGRES_PASSWORD`, and distinct `API_KEY` / `ADMIN_API_KEY` (`>= 16` chars, non-placeholder), plus `DATABASE_URL=postgresql+psycopg://<POSTGRES_USER>:<POSTGRES_PASSWORD>@db:5432/<POSTGRES_DB>`.
2. Start PostgreSQL 17, FastAPI (`backend/Dockerfile`), and Streamlit (`frontend/Dockerfile`):
   ```powershell
   docker compose up -d --build
   ```
3. Check service health:
   ```powershell
   docker compose ps
   ```
   The API binds to `127.0.0.1:8000`, runs `alembic upgrade head` automatically at startup, persists PostgreSQL state in the `pgdata` volume, mounts `./artifacts`, `./data`, and `./config` (read-only), and serves the Streamlit UI on port `8501`.

---

## Automated Testing & Linting

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -v
```
#   c u s t o m e r - c h u r n - i n t e l l i g e n c e  
 #   c u s t o m e r - c h u r n - i n t e l l i g e n c e  
 