FROM node:22-bookworm-slim AS frontend
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ECHOTRACE_DATA_DIR=/app/data \
    ECHOTRACE_DOCKER=1
WORKDIR /app
COPY pyproject.toml ./
COPY echotrace/ echotrace/
COPY prompts/ prompts/
COPY --from=frontend /build/web/dist/ echotrace/static/
RUN cp -a prompts/. echotrace/templates/ && \
    pip install --no-cache-dir . && \
    rm -rf prompts echotrace
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/about', timeout=3)" || exit 1
CMD ["uvicorn", "echotrace.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8765", "--no-access-log"]
