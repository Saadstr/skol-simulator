FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Optional: bake data and trained models into the image so the first page load is fast.
# Remove this line to download and train on first start instead.
RUN python -m scripts.train || echo "Training at build time failed (no network?); the app will train on first start."

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -fs "http://localhost:${PORT}/_stcore/health" || exit 1
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
