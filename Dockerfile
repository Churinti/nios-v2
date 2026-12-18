# syntax=docker/dockerfile:1
# Multi-arch (amd64 + arm64) image for the NIOS edge profile.
# Build: docker buildx build --platform linux/amd64,linux/arm64 -t nios:edge .

ARG PYTHON_VERSION=3.11

# ---------- builder ----------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Core dependencies only (edge profile: no Streamlit/MNE/MOABB).
COPY pyproject.toml requirements.txt ./
COPY src ./src

RUN python -m pip install --upgrade pip \
 && pip install .

# ---------- runtime ----------
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Bring installed packages + console scripts from the builder.
COPY --from=builder /usr/local /usr/local

# Application code and runtime directories.
COPY src ./src
COPY config ./config
COPY models ./models

RUN mkdir -p data/memory data/marketplace models logs \
 && useradd --create-home --shell /bin/bash nios \
 && chown -R nios:nios /app

USER nios

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD nios doctor --json || exit 1

CMD ["nios", "doctor"]