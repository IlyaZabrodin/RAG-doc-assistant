# API image: base dependencies only (no eval extras — RAGAS/LangChain stay
# out of the runtime image to keep it smaller and its attack surface lower).
FROM python:3.11-slim

# torch (pulled in by sentence-transformers) is the bulk of the image size;
# the CPU-only wheel keeps it manageable.
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache

WORKDIR /app

# Install deps first so code changes don't invalidate the dependency layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu .

EXPOSE 8000

# Non-root user: standard container hardening.
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "ragdoc.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
