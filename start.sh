#!/bin/sh
set -e

export API_BASE="http://127.0.0.1:8000/api/v1"

# Start FastAPI backend internally
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &

# Start Streamlit UI on Render's public port
exec streamlit run frontend/app.py \
  --server.port "${PORT:-8000}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
