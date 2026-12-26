# Multi-stage build for Newsletter Agent Workbench (--demo --public-demo sandbox).
# Stage 1 compiles and verifies the React + TypeScript UI; Stage 2 packages the Python runtime
# as a minimal non-root image with a /healthz check.

FROM node:22-slim AS web-builder
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run lint && npm test && npm run build

FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    PORT=8765 \
    NEWSLETTER_AGENT_JSON_LOGS=1 \
    HOME=/home/appuser

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ ./src/
COPY evals/results/ ./evals/results/
COPY --from=web-builder /build/src/newsletter_agent/ui_dist/ ./src/newsletter_agent/ui_dist/

RUN uv sync --locked --no-dev --no-editable \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app /home/appuser

ENV PATH="/app/.venv/bin:${PATH}"
USER appuser
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8765\")}/healthz', timeout=3)"

# Strictly launches the synthetic public demo sandbox (live Gmail mode refuses --public-demo).
CMD ["newsletter-agent", "ui", "--demo", "--public-demo", "--no-open"]
