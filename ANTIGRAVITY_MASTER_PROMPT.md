# ANTIGRAVITY_MASTER_PROMPT.md

**Project:** Customer Churn Prediction & Retention Intelligence Platform

---

## 0. Instructions to Antigravity (read first)

You are acting as senior data scientist, ML engineer, full-stack developer and software architect. Build this project **one phase at a time** (section 15).

Rules that apply to every phase:

1. Before coding a phase, list the files you will create or change and wait for approval.
2. After a phase, run its tests, report the results honestly, and stop.
3. Never hardcode predictions, metrics, chart values or sample rows. Every number shown comes from database records, the dataset or a model output.
4. If an input is missing, show an empty or "Awaiting data" state. Never show zero or a guess.
5. The frontend calls only the API. It never imports the model or opens a database connection.
6. Training and serving use the same preprocessing code.
7. Do not add technologies beyond this document without asking.
8. Use type hints, short functions, docstrings on public functions, and no business logic in route handlers or page files.
9. Use Python 3.12. Pin every dependency in lock/requirements files. Target Streamlit 1.68.
10. If something here is ambiguous or does not work with the installed library versions, say so and propose a fix.

---

## 1. Project overview

### Business problem
Losing a subscriber loses recurring revenue, and replacing one usually costs more than keeping one. Retention teams have limited budget, so they need to know **who** is likely to leave, **why** the model thinks so, and **what** to try first.

### Objectives
- Predict churn probability for one customer or a batch.
- Explain predictions globally and per customer with SHAP.
- Segment customers by behaviour.
- Suggest rule-based retention actions and track their status.
- Keep an audit trail of every prediction.
- Monitor data and prediction drift.

### Target users
| User | Needs |
| --- | --- |
| Retention manager | Priority list, actions, status |
| Data analyst | Filters, segments, exports |
| Data scientist | Model comparison, explanations, monitoring |
| Executive | Churn rate, exposure, main drivers |

### Scope
| MVP | Later |
| --- | --- |
| Ingestion, training, four-model comparison | Login and roles |
| Single and batch prediction | Editing rules in the UI |
| Dashboard, customers, SHAP, history | Scheduled monitoring |
| K-Means segments, rule-based actions | Outcome tracking and uplift testing |
| Docker Compose | Cloud deployment, CI/CD |

### Limits of the dataset (show these in the app's About panel)
- IBM Telco is a **single snapshot** of a fictional telecom company, with no event dates. There are no historical trends and no time-based validation.
- The churn label has no precisely defined forward-looking window, so do not claim "will churn in 30 days".
- Monitoring can only compare new predictions submitted to this app against the training data.
- Retention actions are suggestions. Nothing here proves they reduce churn.

---

## 2. Application architecture

```mermaid
flowchart LR
  U[User browser] --> F[Streamlit frontend<br/>Plotly + CSS]
  F -->|REST + API key| A[FastAPI<br/>Pydantic]
  A --> S[Service layer]
  S --> P[Prediction]
  S --> X[SHAP explainer]
  S --> G[Segmentation]
  S --> R[Retention rules]
  S --> M[Monitoring]
  S --> D[Repositories<br/>SQLAlchemy]
  D --> DB[(PostgreSQL)]
  P --> ART[(Model artifacts)]
  X --> ART
  G --> ART
  T[Offline training CLI] --> ART
  T --> DB
  CSV[IBM Telco CSV] --> I[Ingestion CLI] --> DB
  I --> T
```

### Layers
| Layer | Responsibility | May depend on |
| --- | --- | --- |
| Frontend | Display, input, navigation | API only |
| API routes | HTTP, validation, auth | Services, schemas |
| Services | Business logic | Repositories, `ml` package |
| Repositories | Database queries | ORM models |
| `ml` package | Preprocessing, training, inference, SHAP, clustering | Libraries only |

### Flows
- **Training (offline):** database → clean → split → cross-validate → tune → calibrate → evaluate → save artifacts → register model version.
- **Prediction:** request → Pydantic validation → pipeline → probability → risk band → store → respond.
- **Explanation:** stored input + the same model version → SHAP → grouped by original feature.
- **Recommendation:** customer attributes + risk band + positive SHAP drivers → rules → ranked actions.

### Deployment
Three containers (`frontend`, `api`, `db`) on one Docker network. Only the frontend needs to be public. Artifacts live in a mounted volume.

---

## 3. Folder structure

```text
churn-platform/
├── README.md                    # setup, screenshots, results, limitations
├── ANTIGRAVITY_MASTER_PROMPT.md # this blueprint
├── .env.example                 # variable names, no secrets
├── .gitignore                   # .env, data, artifacts, caches
├── docker-compose.yml           # db, api, frontend
├── Makefile                     # ingest, train, score, test, up
├── .github/workflows/ci.yml     # lint and tests on push
├── config/
│   ├── features.yaml            # column lists, exclusions, allowed values
│   ├── training.yaml            # seed, folds, search spaces
│   └── rules.yaml               # seed retention rules
├── data/raw/                    # downloaded CSV (not committed)
├── artifacts/                   # versioned models and reports (not committed)
├── notebooks/01_eda.ipynb       # exploration only; no production logic
├── ml/
│   ├── data.py                  # load, schema checks, cleaning
│   ├── features.py              # engineered features (sklearn transformer)
│   ├── preprocess.py            # ColumnTransformer
│   ├── models.py                # four estimators and search spaces
│   ├── train.py                 # CLI: train, compare, calibrate, save
│   ├── evaluate.py              # metrics, curves, group checks
│   ├── predict.py               # load artifact, score
│   ├── explain.py               # SHAP global and local
│   ├── segment.py               # K-Means and profiling
│   └── drift.py                 # PSI and data quality
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── alembic/                 # database migrations
│   ├── app/
│   │   ├── main.py              # app factory, startup, error handlers
│   │   ├── core/                # settings, security, logging
│   │   ├── api/v1/              # one router per resource
│   │   ├── schemas/             # Pydantic request and response models
│   │   ├── services/            # business logic
│   │   ├── repositories/        # SQLAlchemy queries
│   │   └── db/                  # engine, session, ORM models
│   └── scripts/
│       ├── ingest.py            # CSV to customers table
│       └── score_all.py         # baseline scores for the dashboard
├── frontend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app.py                   # page config, CSS, navigation
│   ├── .streamlit/config.toml   # theme
│   ├── assets/styles.css        # custom styling
│   ├── api_client.py            # the only place HTTP calls happen
│   ├── components/              # KPI card, header, badges, empty states
│   ├── charts/                  # Plotly template and builders
│   └── views/                   # one file per page
└── tests/
    ├── unit/  api/  integration/  model/
    └── conftest.py              # fixtures with small synthetic test rows
```

Synthetic rows are allowed **only** inside tests.

---

## 4. Module breakdown

| Module | What it does | Depends on | Stage |
| --- | --- | --- | --- |
| Data & ingestion | Load, validate, store | Database | MVP 1 |
| Training & model comparison | Train and compare four models | Data | MVP 2 |
| Churn prediction | Single and batch scoring | Model, database | MVP 3 |
| Customer management | Search, filter, profile | Data; scores for risk columns | MVP 4 |
| Prediction history | Audit trail | Prediction | MVP 4 |
| Executive dashboard | KPIs and drivers | Data, scores, SHAP global | MVP 5 |
| SHAP explainability | Global and local | Model | MVP 5 |
| Segmentation | K-Means groups | Data | MVP 6 |
| Retention recommendations | Rule-based actions | Prediction, SHAP | MVP 6 |
| Model monitoring | Drift and quality | Prediction history, training baseline | MVP 7 |
| Settings | Model, thresholds, rules | All of the above | MVP 7 |
| Authentication | Login, roles | API security | Later |

Implement in stage order. Each module has its own router, service, schema, page and tests where applicable.

---

## 5. UI/UX design plan

### Design system
| Item | Value |
| --- | --- |
| Sidebar | Navy `#0B1630`, hover `#1B2A4A` |
| Accent | Blue `#2563EB` |
| Background | White `#FFFFFF`, surfaces `#F8FAFC`, borders `#E2E8F0` |
| Text | `#0F172A`, secondary `#64748B` |
| Risk | High `#DC2626`, Medium `#D97706`, Low `#16A34A`, always with a text label |
| Font | Inter; title 24/700, section 16/600, body 14, KPI 28/700 |
| Spacing | 4, 8, 12, 16, 24, 32 px |
| Cards | 10 px radius, 1 px border, 16 px padding |

### Shared behaviour
- Grouped sidebar: Overview; Customers; Prediction; Model; System.
- Page header: title, description, model version, data load time.
- Every chart card shows its source and row count.
- Loading skeletons, plain-language errors with Retry, and empty states with a next action.
- Selected `customer_id` is kept in session state across pages.
- KPI cards in 4 columns on desktop, 2 on tablet, 1 on phone. Tables scroll horizontally.

### Implementation notes
- Use `st.navigation`/`st.Page`, `st.dataframe(on_select="rerun")`, `st.plotly_chart(theme=None, width="stretch")`, `st.form`, `st.fragment` and `st.dialog(position="right")`.
- Put pages in `views/`. Style keyed containers (`st-key-*`) and your own classes, not generated class names.
- Register one Plotly template: white background, light horizontal grid, blue-led colourway.

### Pages
| Page | KPIs and charts | Tables | Filters | Buttons and interactions |
| --- | --- | --- | --- | --- |
| Executive Dashboard | Customers, observed churn rate, high-risk active customers, monthly revenue at risk (estimate); churn by contract (bar), by tenure band (bar), risk split (donut), top drivers (bar) | Top 10 priority customers | Contract, tenure band, internet service | Click a bar to filter Customers; export summary |
| Customer Management | Matching count | ID, tenure, contract, monthly charges, probability, risk | ID search, risk, contract, tenure, charges | Row opens drawer; Predict, Explain, Recommend; export |
| Churn Prediction | Probability gauge, local driver bar | Batch results and rejected rows | Single / Batch tabs | Load customer, Predict, upload CSV, Score, download |
| Model Comparison | ROC, PR, calibration, confusion matrix | Metrics for all four models with CV mean ± std | Model selector, threshold preview | Set active model (with confirmation) |
| SHAP Explainability | Importance, beeswarm, dependence, waterfall | Factor list | Global / Individual, feature, customer | Click feature for dependence |
| Segmentation | Scatter, cluster sizes, churn rate per cluster | Cluster profile | Run, cluster | Run clustering, rename cluster, view members, export |
| Retention | Customer risk and drivers | Work queue, action cards | Risk, segment, status | Generate, accept, dismiss with reason, update status |
| Prediction History | Volume by risk band | All predictions | Date, model, risk, source, ID | Detail drawer, re-score (new row), export |
| Model Monitoring | Status banner, PSI bar, distributions, score trend | Data quality | Window, model version | Run report, download |
| Settings | None | Rules, model versions | Tabs: Model, Risk, Rules, Monitoring, System | Save with confirmation |

**Revenue at risk** = sum of (churn probability × `MonthlyCharges`) over customers with `Churn = No`. Label it "Estimate". The dataset has no currency field, so make the currency label a setting.

---

## 6. Database design (PostgreSQL)

All tables have `created_at TIMESTAMPTZ NOT NULL DEFAULT now()`. UUIDs use `gen_random_uuid()`.

| Table | Columns (PK and FK marked) |
| --- | --- |
| `customers` | `customer_id VARCHAR(20)` **PK**; `gender`; `senior_citizen BOOLEAN`; `partner`; `dependents`; `tenure INT CHECK >= 0`; `phone_service`; `multiple_lines`; `internet_service`; `online_security`; `online_backup`; `device_protection`; `tech_support`; `streaming_tv`; `streaming_movies`; `contract`; `paperless_billing`; `payment_method`; `monthly_charges NUMERIC(10,2)`; `total_charges NUMERIC(12,2) NULL`; `churn BOOLEAN NULL` |
| `model_versions` | `id UUID` **PK**; `name`; `algorithm`; `version`; `artifact_path`; `artifact_sha256`; `dataset_sha256`; `params JSONB`; `metrics JSONB`; `threshold NUMERIC(5,4)`; `output_space`; `is_active BOOLEAN` |
| `prediction_batches` | `id UUID` **PK**; `filename`; `total_rows`; `scored_rows`; `rejected_rows`; `errors JSONB` |
| `predictions` | `id UUID` **PK**; `customer_id` **FK → customers NULL**; `model_version_id` **FK → model_versions**; `batch_id` **FK → prediction_batches NULL**; `source` (`single`, `batch`, `baseline`); `input JSONB`; `probability NUMERIC(6,5) CHECK 0..1`; `threshold`; `predicted_churn BOOLEAN`; `risk_band` |
| `explanations` | `prediction_id UUID` **PK, FK → predictions**; `base_value DOUBLE PRECISION`; `output_space`; `contributions JSONB` |
| `segmentation_runs` | `id UUID` **PK**; `k INT`; `features JSONB`; `silhouette`; `artifact_path`; `is_active BOOLEAN` |
| `clusters` | `id UUID` **PK**; `run_id` **FK → segmentation_runs**; `cluster_no INT`; `name`; `profile JSONB`; unique (`run_id`, `cluster_no`) |
| `customer_segments` | `run_id` **FK**; `customer_id` **FK**; `cluster_id` **FK → clusters**; **PK** (`run_id`, `customer_id`) |
| `retention_rules` | `id UUID` **PK**; `code` unique; `conditions JSONB`; `action`; `channel`; `priority INT`; `estimated_cost NUMERIC NULL`; `enabled BOOLEAN` |
| `recommendations` | `id UUID` **PK**; `prediction_id` **FK → predictions**; `rule_id` **FK → retention_rules**; `action_snapshot`; `reason`; `status`; `owner`; `notes`; `updated_at` |
| `monitoring_reports` | `id UUID` **PK**; `model_version_id` **FK**; `window_start`; `window_end`; `sample_size`; `metrics JSONB`; `status` |
| `app_settings` | `key VARCHAR` **PK**; `value JSONB`; `updated_at` |
| `users` (later) | `id UUID` **PK**; `email` unique; `password_hash`; `role`; `is_active` |

**Relationships:** one customer has many predictions. One model version has many predictions. One prediction has zero or one explanation and many recommendations. One segmentation run has many clusters and assignments.

**Constraints and indexes:** partial unique indexes so only one model version and one segmentation run are active. Index `predictions(customer_id, created_at DESC)`, `predictions(created_at)`, `predictions(risk_band)`, `customers(contract)`. Manage schema changes with Alembic.

---

## 7. API design (FastAPI, base path `/api/v1`)

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /health` | none | API, database and model status |
| `GET /dashboard/summary` | filter query params | KPIs, chart series, priority list, `generated_at` |
| `GET /customers` | `search, risk, contract, tenure_min, tenure_max, page, page_size<=200, sort` | `items, total, page` |
| `GET /customers/{id}` | path | profile and latest prediction |
| `POST /predictions` | customer features, or `customer_id` | prediction object |
| `POST /predictions/batch` | CSV upload, max 5 MB and 10,000 rows | batch summary, row errors |
| `GET /predictions` | `from, to, model_version, risk, source, customer_id, page` | paged list |
| `GET /predictions/{id}` | path | input, output, explanation |
| `GET /predictions/{id}/explanation` | path | base value, output space, grouped contributions |
| `GET /models` | none | versions with metrics |
| `GET /models/{id}/evaluation` | `threshold` optional | curves, confusion matrix, metrics |
| `POST /models/{id}/activate` | admin key | active version |
| `GET /explain/global` | `model_version` | importance and sampled SHAP points |
| `POST /segments/run` | `k` (2–8) | run ID, cluster profiles |
| `GET /segments` | none | active run, clusters, points |
| `PATCH /segments/clusters/{id}` | `name` (1–60 chars) | cluster |
| `POST /recommendations/generate` | `prediction_id` | ranked actions |
| `GET /recommendations` | `status, risk, owner, page` | paged queue |
| `PATCH /recommendations/{id}` | `status, owner, notes` | updated record |
| `POST /monitoring/run` | `window_days` | report |
| `GET /monitoring/reports` | paging | reports |
| `GET /settings`, `PUT /settings` | typed settings (admin key to write) | settings |
| `GET /rules`, `PUT /rules/{id}` | rule body (admin key to write) | rules |

### Prediction request
```json
{
  "tenure": "<int 0-120>",
  "phone_service": "<Yes|No>",
  "multiple_lines": "<Yes|No|No phone service>",
  "internet_service": "<DSL|Fiber optic|No>",
  "online_security": "<Yes|No|No internet service>",
  "online_backup": "<same options>",
  "device_protection": "<same options>",
  "tech_support": "<same options>",
  "streaming_tv": "<same options>",
  "streaming_movies": "<same options>",
  "partner": "<Yes|No>",
  "dependents": "<Yes|No>",
  "contract": "<Month-to-month|One year|Two year>",
  "paperless_billing": "<Yes|No>",
  "payment_method": "<Electronic check|Mailed check|Bank transfer (automatic)|Credit card (automatic)>",
  "monthly_charges": "<float >= 0>",
  "total_charges": "<float >= 0 or null>"
}
```

### Prediction response (types only, not values)
```json
{
  "prediction_id": "<uuid>",
  "probability": "<float 0-1>",
  "predicted_churn": "<bool>",
  "risk_band": "<low|medium|high>",
  "threshold": "<float>",
  "model_version": "<string>",
  "created_at": "<ISO 8601>"
}
```

### Validation
- Use `Literal`/enum fields, numeric bounds and `extra="forbid"`.
- If `phone_service` is `No`, `multiple_lines` must be `No phone service`.
- If `internet_service` is `No`, all six internet add-ons must be `No internet service`, and otherwise must not be.
- `total_charges` may be null only when `tenure` is 0.

### Errors
`{"error": {"code": "...", "message": "...", "details": [...], "request_id": "..."}}` with 400, 401, 404, 409, 413, 422, 500, or 503 when no model is active.

---

## 8. Machine learning pipeline

### Ingestion
- Source: IBM Telco Customer Churn CSV. The common version has 7,043 rows and 21 columns. Report the actual shape; do not hardcode it.
- Record the file's SHA-256. Check required columns, types, allowed values and duplicate `customerID`.

### Cleaning
- `TotalCharges` is read as text and contains blanks, typically for `tenure = 0`. Convert to numeric and set those to 0 when tenure is 0; otherwise leave missing and impute inside the pipeline.
- Trim strings. Map `Churn` Yes/No to 1/0. Map `SeniorCitizen` to boolean.

### Features
- Exclude `customerID`. Exclude `gender` and `SeniorCitizen` from the model by default and keep them for group performance checks.
- If using the extended IBM version, exclude churn reason, churn score and similar post-outcome fields.
- Engineered, inside the pipeline: `addon_count`, `is_auto_pay`, `is_month_to_month`, `avg_monthly_spend` (safe when tenure is 0).
- `ColumnTransformer`: median imputation and scaling for numeric; `OneHotEncoder(handle_unknown="ignore")` for categorical.

### Split and validation
- Stratified 80/20 train/test with a fixed seed. Lock the test set.
- Stratified 5-fold cross-validation on training data only. All preprocessing is fitted inside each fold.

### Models and tuning
| Model | Imbalance handling | Main search parameters |
| --- | --- | --- |
| Logistic Regression | `class_weight` | `C`, penalty |
| Random Forest | `class_weight` | trees, depth, `min_samples_leaf`, `max_features` |
| XGBoost | `scale_pos_weight` | trees, depth, learning rate, subsample, column sample |
| LightGBM | `class_weight` | trees, `num_leaves`, learning rate, `min_child_samples` |

Use `RandomizedSearchCV` with a bounded number of iterations, scoring on average precision. Also record a majority-class baseline.

### Calibration, threshold and selection
- Class weighting distorts probabilities. Calibrate with `CalibratedClassifierCV(ensemble=False)` on the training data.
- Choose the threshold from out-of-fold calibrated predictions (default: maximise F1; optionally a business cost function).
- Select the model on cross-validation: average precision first, then Brier score. If results are within one standard deviation, prefer the simpler model.
- Evaluate on the test set once: precision, recall, F1, ROC-AUC, PR-AUC, Brier, confusion matrix, calibration curve, and results by gender and senior status.

### Saving
`artifacts/<version>/` contains `pipeline.joblib`, `base_estimator.joblib` (if needed for SHAP), `metadata.json`, `metrics.json`, `test_predictions.parquet`, `oof_predictions.parquet`, `baseline_stats.json` and `shap_global.npz`. Register the version in `model_versions`.

### Baseline scores for the dashboard
`score_all.py` must not score training rows with the model fitted on them. Store **out-of-fold** probabilities for training customers and held-out probabilities for test customers, with `source = baseline`. SHAP explanations come from the final model, so for training customers label them as explaining the final model, whose score may differ slightly from the stored baseline score.

---

## 9. Explainability (SHAP)

| Model | Explainer | Typical output space |
| --- | --- | --- |
| Logistic Regression | `LinearExplainer` | log-odds |
| Random Forest | `TreeExplainer` | probability |
| XGBoost, LightGBM | `TreeExplainer` | log-odds |

- Verify the output space in code and store it. Add a smoke test per model, because SHAP and boosting library versions can be incompatible.
- Explain the fitted model **before** calibration, and say so in the UI: calibration changes the probability scale, so contributions do not add up to the displayed probability.
- Sum one-hot and derived columns back to readable feature names. Document how engineered features are labelled.
- **Global:** computed at training on a test-set sample: mean absolute importance, beeswarm and dependence.
- **Individual:** computed on request, cached in `explanations`, shown as a waterfall plus sentences such as "Month-to-month contract pushes the score up".
- Always show: "These describe the model's behaviour, not proven causes of churn."

---

## 10. Customer segmentation (K-Means)

- Features: `tenure`, `MonthlyCharges`, `addon_count`, contract length in months, `is_auto_pay`, internet service (one-hot).
- **Do not** cluster on `Churn` or predicted probability.
- Scale features. Test k from 2 to 8 with silhouette and inertia. Check stability across several seeds. Choose an interpretable k; do not rely on one metric.
- Profile each cluster afterwards: size, median tenure and charges, common contract and services, observed churn rate, average predicted risk.
- Default names are "Cluster 1", "Cluster 2", and so on. Users rename them after reading the profile.
- Save the pipeline, run metadata and assignments. Cluster numbers can change between runs, so names belong to a run.
- Also offer a simple Value × Risk grid using monthly charges and risk band.

---

## 11. Retention recommendation engine

**Inputs:** customer attributes, probability and risk band, and features with positive SHAP contributions.

A rule fires when its attribute conditions match, the risk band qualifies and, where set, its driver is among the top five positive contributors.

| Code | Condition | Driver | Suggested action | Channel |
| --- | --- | --- | --- | --- |
| R01 | Month-to-month contract | contract | Offer a 1-year plan with a loyalty benefit | Call |
| R02 | Tenure 12 months or less | tenure | Onboarding check-in | Call |
| R03 | Internet customer without tech support | tech support | Trial tech support | Email |
| R04 | Internet customer without online security | online security | Offer security add-on trial | Email |
| R05 | Electronic check payment | payment method | Encourage automatic payment | SMS |
| R06 | Fiber optic customer | internet service | Service quality follow-up | Call |
| R07 | Monthly charges above the 75th percentile | monthly charges | Plan and price review | Call |

These are starting assumptions to review with a domain expert.

- Store rules in the database, seeded from `rules.yaml`. Do not use `eval`; support a fixed set of operators (`eq`, `in`, `lte`, `gte`).
- Return at most three actions, ordered by rule priority then SHAP contribution. Order the work queue by probability × monthly charges.
- Each card shows why it fired. Low-risk customers get no offer by default.
- Statuses: `new`, `accepted`, `dismissed`, `contacted`, `retained`, `churned`. Validate allowed transitions.
- Show no expected uplift or savings. Those need recorded outcomes and a control group.

### Default risk bands
Low below the medium cut-off; medium from the medium cut-off; high from the high cut-off. Start with 0.30 and 0.60 as editable assumptions. The decision threshold is separate from the display bands.

---

## 12. Security and validation

- **Secrets:** `.env` only, never committed. Variables: `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DATABASE_URL`, `API_KEY`, `ADMIN_API_KEY`, `API_BASE_URL`, `MODEL_DIR`, `LOG_LEVEL`. Fail at startup if a required one is missing.
- **API:** key in the `X-API-Key` header, constant-time comparison, separate admin key, request size limits, restricted CORS. An API key is not user login; do not expose a public deployment with real data without authentication.
- **Database:** ORM or parameterised queries only, a non-superuser application account, no public port, documented `pg_dump` backup.
- **Uploads:** check extension, size, encoding, columns and row count. Escape cells beginning with `=`, `+`, `-` or `@` in CSV exports.
- **HTML:** escape all data inserted into custom HTML.
- **Artifacts:** load only files produced by this project and verify the SHA-256, because `joblib` files can execute code.
- **Errors:** no stack traces in responses. Log them server-side with a request ID.
- **Logging:** structured logs with time, route, status, duration and request ID. No full customer records or secrets.

---

## 13. Testing

| Level | Tool | Covers |
| --- | --- | --- |
| Unit | pytest | Cleaning, features, rules, risk bands, PSI, validators |
| API | FastAPI `TestClient` | Status codes, schemas, auth, invalid input, batch errors |
| Integration | pytest with a PostgreSQL test database | Ingest → train small model → predict → explain → recommend |
| Model | pytest + evaluation report | No leakage, beats baseline, probabilities in 0–1, same input gives same output, save/load parity |
| Frontend | Streamlit `AppTest` + manual checklist | Pages load with and without data; responsive layout |

Required cases: tenure 0 with blank total charges; unknown category; contradictory service fields; no active model; empty database; API unreachable.

A model is accepted only if it beats the majority baseline and Logistic Regression is reported alongside it. Compare against earlier versions before activation. Do not set target scores in advance.

---

## 14. Deployment

### Docker Compose outline
```yaml
services:
  db:
    image: postgres:17
    env_file: .env
    volumes: [pgdata:/var/lib/postgresql/data]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}"]
      interval: 5s
      retries: 10
  api:
    build: { context: ., dockerfile: backend/Dockerfile }
    env_file: .env
    volumes: [./artifacts:/app/artifacts]
    depends_on: { db: { condition: service_healthy } }
  frontend:
    build: { context: ., dockerfile: frontend/Dockerfile }
    env_file: .env
    ports: ["8501:8501"]
    depends_on: [api]
volumes:
  pgdata:
```

- Use slim Python images and a non-root user. Install LightGBM's OpenMP runtime (`libgomp1`) in images that need it.
- In a stricter setup, give the frontend only `API_BASE_URL` and `API_KEY`, not database or admin secrets.
- First run: start `db`, run migrations, ingest, train, activate, score all, start the rest. Provide these as `make` targets.

### Cloud
1. **Simplest:** one small Linux VM running Docker Compose, behind an HTTPS reverse proxy with access control.
2. **Managed:** a container platform for `api` and `frontend` plus managed PostgreSQL.

Check current pricing and free-tier limits before choosing. CI runs lint and tests on every push.

---

## 15. Development roadmap

| Phase | Build | Done when |
| --- | --- | --- |
| 0 | Repo, config, Compose with PostgreSQL, CI | `db` healthy, empty tests pass |
| 1 | EDA, schema, migrations, ingestion | Row count matches the CSV; re-run makes no duplicates |
| 2 | Preprocessing, four models, evaluation, artifacts | Comparison report generated; reload gives identical scores |
| 3 | FastAPI core, prediction and model endpoints, baseline scoring | API tests pass |
| 4 | Frontend shell, design system, Prediction, Customers, History, Model Comparison | Pages use API data only |
| 5 | SHAP endpoints and page, Executive Dashboard | Totals match an independent pandas check |
| 6 | Segmentation and retention engine | Every action shows its reason |
| 7 | Monitoring and Settings | Small samples show "Not enough data" |
| 8 | Hardening, tests, Docker images, README | Clean clone runs from documented steps |
| Later | Authentication, rule editor, outcomes, cloud deployment | As prioritised |

### Monitoring details for phase 7
- Compare logged inputs and scores (`single` and `batch` sources only) with `baseline_stats.json`.
- PSI bands, as editable rules of thumb: below 0.10 stable, 0.10–0.25 watch, above 0.25 investigate.
- Require a configurable minimum sample (start at 100).
- Actual precision and recall stay unavailable until real outcomes are recorded.

---

## 16. Kickoff prompt

```text
Read ANTIGRAVITY_MASTER_PROMPT.md completely.
Summarise the architecture in your own words and list any conflicts or risks.
Then propose the file list for Phase 0 only and wait for my approval.
Follow every rule in section 0.
```
