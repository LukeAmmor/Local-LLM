# The backend image: Python 3.12, the locked packages, and the package `app`.
#
# Built by docker-compose.yml from the repository root (the build needs
# pyproject.toml and uv.lock); .dockerignore keeps everything else out: no
# .env, no documents, no model weights ever enter the image.
#
# TORCH_GROUP chooses PyTorch, exactly as on the command line (pyproject.toml):
#   cpu    PyTorch without CUDA  (profile cpu)
#   cu130  PyTorch with CUDA 13  (profile gpu)

FROM ghcr.io/astral-sh/uv:0.11.18 AS uv

FROM python:3.12-slim
ARG TORCH_GROUP=cpu
COPY --from=uv /uv /usr/local/bin/uv
# Use the image's Python; copy packages out of the build cache (a link would point outside the image).
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app

# 1. The packages only: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group ${TORCH_GROUP} --no-install-project

# 2. Our code (seconds to rebuild). README.md is part of the package description in pyproject.toml.
COPY README.md ./
COPY backend/app backend/app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group ${TORCH_GROUP}

# bge-m3 and the reranker are downloaded at the first start into /models, a Docker volume.
# The container does not run as root (`user:` in docker-compose.yml), whatever the user's number is:
# /models is writable by everyone, and HOME is a folder that always exists.
RUN mkdir -m 777 /models
ENV PATH=/app/.venv/bin:$PATH HF_HOME=/models HOME=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

CMD ["python", "-m", "app.api"]
