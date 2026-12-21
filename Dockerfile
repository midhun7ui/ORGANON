FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/Organon \
    HF_HOME=/home/organon/.cache/huggingface

WORKDIR /app

# Install runtime OS packages required for healthchecks and PDF/HTTPS support.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so sentence-transformers skips multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && rm -rf /root/.cache/pip

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml alembic.ini config.example.yaml config.local.yaml ./
COPY Organon ./Organon
COPY scripts/docker-entrypoint.sh /usr/local/bin/organon-entrypoint.sh

RUN printf '#!/bin/sh\nexec python -m core "$@"\n' > /usr/local/bin/organon \
    && chmod +x /usr/local/bin/organon /usr/local/bin/organon-entrypoint.sh \
    && groupadd --system organon \
    && useradd --system --gid organon --create-home --home-dir /home/organon organon \
    && mkdir -p /home/organon/.cache/huggingface \
    && chown -R organon:organon /app /home/organon

USER organon

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["/usr/local/bin/organon-entrypoint.sh"]
