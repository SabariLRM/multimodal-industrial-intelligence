# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

WORKDIR /app

# System libraries needed for OpenCV, PyMuPDF, and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY app/ ./app/
COPY evaluation/ ./evaluation/
COPY tests/ ./tests/
COPY docs/ ./docs/
COPY data/sample_media/ ./data/sample_media/
COPY artifacts/eda/ ./artifacts/eda/
COPY artifacts/eval_results/ ./artifacts/eval_results/
COPY artifacts/models/ ./artifacts/models/
COPY pyproject.toml README.md .env.example ./

RUN mkdir -p data/datasets data/manuals data/sample_media data/vector_store \
    artifacts/eda artifacts/models artifacts/outputs artifacts/eval_results

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
