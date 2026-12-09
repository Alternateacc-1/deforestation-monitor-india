# Linux CPU runtime for this project: Python 3.12, CPU torch and the pinned packages. The code is not copied in:
# mount the repository at /work (see .github/workflows/tests.yml). Built and tested in CI by image.yml.

# python:3.12-slim, multi-platform index digest taken on 2026-12-09
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

LABEL org.opencontainers.image.source="https://github.com/Alternateacc-1/deforestation-monitor-india" \
      org.opencontainers.image.description="Linux CPU runtime for deforestation-monitor-india" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs OpenMP (libgomp1), rasterio needs libexpat1. The installed Debian package versions go into a file
# so runs can record them.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libexpat1 \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /usr/local/share/defmon \
 && dpkg-query -W -f='${Package}=${Version}\n' > /usr/local/share/defmon/apt-packages.txt

# two steps: CPU torch from the PyTorch index (hash-checked, so no CUDA build can get in), then the rest from PyPI
COPY docker/torch-cpu.txt /tmp/torch-cpu.txt
RUN pip install --no-deps --require-hashes --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch-cpu.txt \
 && rm /tmp/torch-cpu.txt
# The Linux lock: the exact wheels, hash-checked. --no-deps: it lists every dependency, so pip cannot swap in a
# CUDA torch; pip check confirms it is complete. The report lets CI check that the lock still matches the image.
COPY requirements-linux.lock.txt /tmp/requirements.txt
RUN pip install --no-deps --require-hashes --report /usr/local/share/defmon/pip-report.json -r /tmp/requirements.txt \
 && pip check \
 && rm /tmp/requirements.txt

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /work
ENV PYTHONPATH=/work/src
