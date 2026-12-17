# Production container compatible with Hugging Face Spaces (Docker SDK, port 7860)
# and any container host honoring the PORT environment variable.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTIMENT_PRELOAD=background \
    PORT=7860

# Create non-root user (UID 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install CPU-only PyTorch first to keep the image smaller and build faster on CPU hosts,
# then install the remaining dependencies and Gunicorn.
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3.0"

COPY requirements.txt requirements-prod.txt ./
RUN pip install -r requirements-prod.txt

COPY --chown=appuser:appuser . .

RUN mkdir -p /app/data/uploads /app/models /app/.cache/huggingface && \
    chown -R appuser:appuser /app/data /app/models /app/.cache

USER appuser

EXPOSE 7860

# Single worker + multiple threads so the 278M-param transformer is loaded once in shared RAM.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 180 wsgi:app"]
