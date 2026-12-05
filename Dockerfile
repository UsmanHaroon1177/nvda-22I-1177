# NVDA Market Intelligence service image (API + autonomous agent + mock + training CLI)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app
# make: `make test` / `make train` inside the container; git: commit id for MLflow tags
RUN apt-get update && apt-get install -y --no-install-recommends make git \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --prefer-binary -r requirements.txt

COPY pyproject.toml Makefile ./
COPY src ./src
COPY tests ./tests
RUN pip install --no-deps -e .

ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}
LABEL org.opencontainers.image.source="https://github.com/UsmanHaroon1177/nvda-22I-1177" \
      org.opencontainers.image.revision="${GIT_SHA}"

# runtime state lives on named volumes; never inside the image
RUN useradd -m -u 1000 app && mkdir -p /state /evidence /data && chown -R app /state /evidence /app
USER app
VOLUME ["/state", "/evidence"]
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=4).status==200 else 1)"

CMD ["uvicorn", "nvda.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
