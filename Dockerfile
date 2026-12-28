# syntax=docker/dockerfile:1
FROM node:24-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-group dev --extra qdrant

FROM python:3.13-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=deps /app/.venv ./.venv
# OCR weights and the tokenizer come from hosts that are not always reachable at run time, so bake them in.
RUN EASYOCR_MODULE_PATH=/app/models/easyocr TIKTOKEN_CACHE_DIR=/app/models/tiktoken .venv/bin/python -c \
    "import easyocr, tiktoken; easyocr.Reader(['en'], gpu=False, verbose=False); tiktoken.get_encoding('o200k_base')"
COPY app.py LICENSE ./
COPY src ./src
COPY evals/__init__.py evals/fetch_docs.py evals/build_corpus.py ./evals/
COPY --from=ui /ui/dist ./frontend/dist
RUN mkdir -p data && chown appuser:appuser data
USER appuser

# The remaining models are downloaded on first use and kept on the data volume.
ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HOST=0.0.0.0 \
    PORT=8000 \
    HF_HOME=/app/data/models/huggingface \
    EASYOCR_MODULE_PATH=/app/models/easyocr \
    TIKTOKEN_CACHE_DIR=/app/models/tiktoken

EXPOSE 8000
CMD ["python", "app.py"]
