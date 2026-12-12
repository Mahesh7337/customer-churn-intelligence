#!/usr/bin/env bash
set -euo pipefail

cd /app

mkdir -p /tmp/nginx/body /tmp/nginx/proxy /tmp/nginx/fastcgi /tmp/nginx/uwsgi /tmp/nginx/scgi

if [ -z "${DATABASE_URL:-}" ]; then
    echo "ERROR: DATABASE_URL environment variable is required." >&2
    exit 1
fi

if [ "${REQUIRE_EXTERNAL_DB:-false}" = "true" ]; then
    case "${DATABASE_URL,,}" in
        sqlite*)
            echo "ERROR: Local SQLite DATABASE_URL is disallowed in this deployment. Configure an external PostgreSQL DATABASE_URL." >&2
            exit 1
            ;;
    esac
fi

if [ -z "${API_KEY:-}" ] || [ -z "${ADMIN_API_KEY:-}" ]; then
    echo "ERROR: API_KEY and ADMIN_API_KEY environment variables are required." >&2
    exit 1
fi

export API_BASE_URL="${API_BASE_URL:-http://127.0.0.1:8000/api/v1}"

echo "[start-hf] Running Alembic migrations..."
alembic -c backend/alembic.ini upgrade head

echo "[start-hf] Running idempotent database bootstrap..."
python -m backend.scripts.bootstrap

API_PID=""
UI_PID=""
NGINX_PID=""

cleanup() {
    echo "[start-hf] Shutting down services..."
    for pid in "$NGINX_PID" "$UI_PID" "$API_PID"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    wait || true
}
trap cleanup SIGTERM SIGINT

echo "[start-hf] Starting FastAPI backend on 127.0.0.1:8000..."
uvicorn backend.app.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --workers 1 \
    --proxy-headers \
    --forwarded-allow-ips="127.0.0.1" &
API_PID=$!

for _ in $(seq 1 45); do
    if curl -fsS http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "ERROR: FastAPI backend exited prematurely." >&2
        exit 1
    fi
    sleep 1
done

if ! curl -fsS http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then
    echo "ERROR: FastAPI backend failed health check on port 8000." >&2
    cleanup
    exit 1
fi

echo "[start-hf] Starting Streamlit frontend on 127.0.0.1:8501..."
streamlit run frontend/app.py \
    --server.port=8501 \
    --server.address=127.0.0.1 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false &
UI_PID=$!

for _ in $(seq 1 45); do
    if curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$UI_PID" 2>/dev/null; then
        echo "ERROR: Streamlit frontend exited prematurely." >&2
        cleanup
        exit 1
    fi
    sleep 1
done

if ! curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null 2>&1; then
    echo "ERROR: Streamlit frontend failed health check on port 8501." >&2
    cleanup
    exit 1
fi

echo "[start-hf] Validating and starting Nginx reverse proxy on port 7860..."
nginx -t -c /app/deploy/nginx/nginx.conf -p /tmp/nginx -e /dev/stderr
nginx -c /app/deploy/nginx/nginx.conf -p /tmp/nginx -e /dev/stderr -g "daemon off;" &
NGINX_PID=$!

# Supervise all child processes; exit non-zero if any required process stops
while true; do
    for pid_info in "API:$API_PID" "Streamlit:$UI_PID" "Nginx:$NGINX_PID"; do
        name="${pid_info%%:*}"
        pid="${pid_info##*:}"
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "ERROR: $name process ($pid) exited unexpectedly." >&2
            cleanup
            exit 1
        fi
    done
    sleep 2
done
