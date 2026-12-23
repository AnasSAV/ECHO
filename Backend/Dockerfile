FROM python:3.12-slim

# ffmpeg: decodes the formats libsndfile can't read, such as .m4a
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU build by default; compose.gpu.yml passes a CUDA index instead
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url "$TORCH_INDEX_URL" \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Uploads, the database and downloaded model weights live in volumes, writable by the app's user
ENV HF_HOME=/cache/huggingface NUMBA_CACHE_DIR=/tmp/numba PYTHONUNBUFFERED=1
RUN useradd --create-home echo \
    && mkdir -p uploads storage data /cache/huggingface \
    && chown -R echo:echo uploads storage /cache
USER echo
VOLUME ["/app/uploads", "/app/storage", "/cache/huggingface"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One worker: each one would load its own copy of the models
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
