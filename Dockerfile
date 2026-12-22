FROM python:3.11-slim
WORKDIR /app
ENV MODEL_CACHE=/app/models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# download models at build time so the first request is not slow
RUN python -c "from fastembed import TextEmbedding as E; from fastembed.rerank.cross_encoder import TextCrossEncoder as R; E('BAAI/bge-small-en-v1.5', cache_dir='/app/models'); R('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/app/models')"
COPY . .
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}
