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
    PYTHONPATH=/app/src \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

WORKDIR /app

# Bring installed packages + console scripts from the builder.
COPY --from=builder /usr/local /usr/local

# Application code and runtime directories.
COPY src ./src
COPY models ./models

# The ONNX v2 tokenizer requests the en_US.UTF-8 locale even when the process
# runs under C.UTF-8, so generate it explicitly in the runtime image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends locales \
 && localedef -i en_US -f UTF-8 en_US.UTF-8 \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p data/memory data/marketplace config models logs \
 && useradd --create-home --shell /bin/bash nios \
 && chown -R nios:nios /app

USER nios

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD nios doctor --json || exit 1

CMD ["nios", "doctor"]