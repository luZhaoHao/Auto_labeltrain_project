# Auto-Tune Studio — single Linux container (RTX 5090 delivery candidate B1).
#
# Runs the complete Studio Web UI (FastAPI + Jinja2 SPA) in one image and one
# container. No Engine mode, no external job API, no second image, no
# Web/Worker split. Persistent application directories are bind-mounted from
# the host by compose.yaml (development) or compose.delivery.yaml (delivery)
# and are created by docker/entrypoint.sh.
#
# The base image and the CUDA 12.8 PyTorch wheels are the B1 candidate for
# RTX 5090 (Blackwell, sm_120). The tag is a historical CUDA image tag: its
# maintenance status and security posture are part of the delivery review and
# this candidate is not accepted until Codex completes the real build and the
# target-server acceptance. Verified linux/amd64 manifest digest on 2026-11-18:
# sha256:59e0e4376a0f16d10b03d3a14344b80a866a1674cb4948cb318291387ac05010
# (recorded for the review; the tag is deliberately used for the build so the
#  file stays buildable on every amd64 host).

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUTO_TUNE_HOST=0.0.0.0 \
    AUTO_TUNE_PORT=8000 \
    AUTO_TUNE_CONFIG_PATH=/data/config/config.yaml

# The runtime CUDA image ships no Python; these are the minimum Linux
# libraries OpenCV and Ultralytics need. curl serves the health probe.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

# The Studio runs as an unprivileged user. The account and its group are created
# with explicit ids so the runtime user is deterministically 10001:10001: the
# entrypoint verifies that pair before it drops privileges and refuses to start
# on any other one.
#
# The directories are created and owned here so a bare container still starts.
# /data/secrets is where compose.yaml mounts the credential named volume: a fresh
# named volume is seeded from this image directory, so the directory has to exist
# here owned by the runtime user, otherwise Docker leaves the mount point owned
# by root, the start-up preflight refuses to run and the operator cannot save an
# API key. The directory itself carries no credential content.
#
# A *host* bind directory that does not exist yet is created by the container
# engine as root:root before the application ever runs, so the entrypoint fixes
# those (and only those, and only their own inode) before dropping privileges.
RUN groupadd --gid 10001 studio \
    && useradd --create-home --uid 10001 --gid 10001 --shell /bin/bash studio \
    && mkdir -p /opt/auto-tune/log /opt/auto-tune/detect /opt/auto-tune/runs \
        /opt/auto-tune/models/weights /data/config /data/datasets /data/secrets \
    && chown -R studio:studio /opt/auto-tune /data

WORKDIR /opt/auto-tune

# CUDA 12.8 wheels first. docker/requirements-runtime.txt deliberately omits
# torch/torchvision so pip cannot resolve a CPU build over these.
COPY --chown=studio:studio docker/requirements-runtime.txt ./docker/requirements-runtime.txt
RUN python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.1 torchvision==0.22.1 \
    && python -m pip install --no-cache-dir \
        -r docker/requirements-runtime.txt

# Only lightweight source and the sanitized template are copied. Local
# artifacts are excluded by .dockerignore.
COPY --chown=studio:studio auto_tune ./auto_tune
COPY --chown=studio:studio docker/entrypoint.sh ./docker/entrypoint.sh
RUN chmod +x ./docker/entrypoint.sh

# Operational probe only: no datasets, models, credentials or training state.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

# The container starts privileged because the first start has to hand the mounted
# directories to the unprivileged user above; the entrypoint does that, drops to
# studio (UID/GID 10001), and only then runs the delivery preflight and the
# Studio. No business code runs as root, and no preparation script is needed
# before `docker compose up -d`. This must stay the last USER instruction: an
# earlier `USER studio` would remove the privileges the initialisation needs.
USER root

ENTRYPOINT ["/opt/auto-tune/docker/entrypoint.sh"]
