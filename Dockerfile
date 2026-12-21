# One image serves both the API and the built React app (single Render service).

# ---- stage 1: build the frontend --------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# VITE_API_BASE_URL is intentionally unset: the app then calls /api on its own origin.
RUN npm run build

# ---- stage 2: API + static files -----------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STATIC_DIR=/srv/static

WORKDIR /srv

# RDKit ships manylinux wheels; libxrender/libexpat cover its drawing and XML dependencies on slim.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libxrender1 libexpat1 \
 && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install -r requirements.txt

COPY backend/app ./app
COPY backend/evals ./evals
COPY --from=web /web/dist ./static

RUN useradd --create-home appuser && mkdir -p /srv/data && chown -R appuser /srv/data
USER appuser

# Render injects $PORT. Client IPs come from X-Forwarded-For only when TRUST_FORWARDED_FOR=true.
CMD ["sh", "-c", "uvicorn app.main:app_factory --factory --host 0.0.0.0 --port ${PORT:-8000}"]
