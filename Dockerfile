# Candor in a container. Published on every version tag (.github/workflows/docker-publish.yml), so usually just:
#   docker run --rm -p 127.0.0.1:8000:8000 -e AUTOML_INSECURE_NETWORK=true -v candor-data:/app/storage ghcr.io/sahilsnghai/candor-ml:latest
# Build it yourself:  docker build -t candor .        (forecasting: --build-arg EXTRAS="timeseries")
FROM python:3.11-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /usr/local/bin/uv
ARG EXTRAS=""
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev $(for e in $EXTRAS; do printf -- "--extra %s " "$e"; done)

FROM python:3.11-slim-bookworm
# libgomp1: LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 candor
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY app ./app
COPY src ./src
COPY scripts ./scripts
COPY examples ./examples
COPY docs/HELP.md docs/THIRD_PARTY.md ./docs/
COPY pyproject.toml params.yaml dvc.yaml configuration.example.json LICENSE NOTICE ./
RUN mkdir -p storage data && chown candor:candor storage data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    # downloaded forecasting models live in the storage volume, so they survive a rebuild
    HF_HOME=/app/storage/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib
USER candor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
# 0.0.0.0 inside the container, so the published port works. Without login this refuses to start unless you opt in
# (AUTOML_INSECURE_NETWORK=true, as docker-compose.yml does while publishing the port on 127.0.0.1 only).
CMD ["python", "-m", "app.serve", "--host", "0.0.0.0", "--port", "8000"]
