# ==============================================================================
# NeuroFlow Ephys - Headless CPU/GPU Batch Spike Sorting Image
#
# Notes:
# - Provides `nf-ephys` headless batch sorting (Kilosort 4, MountainSort 5,
#   Tridesclous 2, SpyKING CIRCUS 2, Lupin), postprocessing, and catalog sync.
# - Phy 2.1 Qt5 interactive GUI runs on the host via `env/env-phy.yml` against
#   the portable `phy_export/params.py` written to EPHYS_OUTPUT_ROOT.
# - Syntax-verified locally; awaiting first `docker build` on a Docker host.
#
# CPU build:
#   docker build -t neuroflow-ephys:cpu -f docker/Dockerfile .
# GPU (Kilosort 4) build:
#   docker build -t neuroflow-ephys:gpu -f docker/Dockerfile \
#     --build-arg BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime \
#     --build-arg INSTALL_EXTRAS=catalog,ks4,nwb,bci .
# ==============================================================================

ARG BASE_IMAGE=python:3.11-slim
ARG INSTALL_EXTRAS=catalog,nwb,bci

FROM ${BASE_IMAGE}

ARG INSTALL_EXTRAS

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY recipes/ recipes/
COPY scripts/ scripts/
COPY plugins/ plugins/
COPY third_party/ third_party/

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -e ".[${INSTALL_EXTRAS}]"

ENV EPHYS_DATA_ROOT=/data/raw \
    EPHYS_OUTPUT_ROOT=/data/sorted \
    EPHYS_SCRATCH_ROOT=/data/scratch \
    EPHYS_CATALOG_DB=/data/catalog/catalog.sqlite \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["nf-ephys"]
CMD ["--help"]
