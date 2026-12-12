FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/app \
    PORT=7860 \
    API_BASE_URL=http://127.0.0.1:8000/api/v1 \
    MODEL_DIR=/app/artifacts \
    CONFIG_DIR=/app/config \
    DATA_PATH=/app/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
    ENVIRONMENT=Production \
    REQUIRE_EXTERNAL_DB=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# libgomp1 is required by LightGBM/XGBoost; nginx proxies port 7860 to Streamlit + FastAPI
RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
COPY frontend/requirements.txt /app/frontend/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/backend/requirements.txt -r /app/frontend/requirements.txt

COPY .streamlit /app/.streamlit
COPY config /app/config
COPY ml /app/ml
COPY backend /app/backend
COPY frontend /app/frontend
COPY deploy /app/deploy
COPY artifacts /app/artifacts
COPY data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv /app/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

RUN chmod +x /app/deploy/start-hf.sh \
    && mkdir -p /tmp/nginx/body /tmp/nginx/proxy /tmp/nginx/fastcgi /tmp/nginx/uwsgi /tmp/nginx/scgi \
    && addgroup --system --gid 1000 appgroup \
    && adduser --system --uid 1000 --ingroup appgroup --home /app appuser \
    && chown -R appuser:appgroup /app /tmp/nginx \
    && chmod -R 777 /tmp/nginx

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/api/v1/health && curl -fsS http://127.0.0.1:7860/_stcore/health || exit 1

ENTRYPOINT ["/bin/bash", "/app/deploy/start-hf.sh"]
