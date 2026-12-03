# Dockerfile: the RideQuote trip-time API as one image (code, config, zone table and one model).
# Build: docker build -t ridequote-api .    (needs models/model.joblib: run python -m src.main first)
# Run:   docker run --rm -p 8000:8000 ridequote-api, then open http://127.0.0.1:8000/docs
# Release builds add: --build-arg MODEL_VERSION=trip_time_model:vN --build-arg GIT_COMMIT=<sha>

# Stage 1 (builder): install the exact packages in conda-lock.yml, then keep only what serving needs
FROM condaforge/miniforge3:25.9.1-0 AS builder

# Serving packages; everything they depend on is kept, every other package in the lock is removed
ARG RUNTIME_ROOTS="python pandas numpy scikit-learn joblib pyyaml python-dotenv wandb fastapi pydantic uvicorn"

COPY conda-lock.yml /tmp/conda-lock.yml
# conda-lock picks this machine's platform from the lock (linux-64 on CI and Render, linux-aarch64 on Apple Silicon)
RUN conda install -n base -y conda-lock \
    && conda-lock install --prefix /opt/env /tmp/conda-lock.yml \
    && conda clean -afy

# Prune: walk the dependencies of RUNTIME_ROOTS in the env's records and force-remove the rest
# (pytest, dvc, black, matplotlib, ipykernel...): smaller image, fewer packages to patch
RUN /opt/env/bin/python - <<'EOF' > /tmp/unused.txt
import json, os, pathlib
records = {}
for path in pathlib.Path("/opt/env/conda-meta").glob("*.json"):
    record = json.loads(path.read_text())
    records[record["name"]] = [spec.split()[0] for spec in record.get("depends", [])]
keep, todo = set(), os.environ["RUNTIME_ROOTS"].split()
while todo:
    name = todo.pop()
    if name in records and name not in keep:
        keep.add(name)
        todo.extend(records[name])
missing = set(os.environ["RUNTIME_ROOTS"].split()) - keep
if missing:
    raise SystemExit(f"RUNTIME_ROOTS not in conda-lock.yml: {sorted(missing)}")
print("\n".join(sorted(set(records) - keep)))
EOF
RUN conda remove --prefix /opt/env --force -y $(cat /tmp/unused.txt) \
    && rm -rf /opt/env/include /opt/env/share/doc /opt/env/share/man \
    && find /opt/env -name "*.a" -delete \
    && conda clean -afy

# Stage 2 (runtime): a slim Debian with the pruned env and only the files the API reads
FROM debian:12.12-slim

ARG MODEL_VERSION=local
ARG GIT_COMMIT=local
# docker inspect and the GHCR page show which commit and model version an image carries
LABEL org.opencontainers.image.revision=$GIT_COMMIT \
      ridequote.model-version=$MODEL_VERSION
# SSL_CERT_FILE: slim Debian has no system certificates; W&B's uploader (wandb-core) needs the
# env's CA bundle to trust its server over HTTPS (prediction logs, MODEL_SOURCE=wandb)
ENV PATH=/opt/env/bin:$PATH \
    SSL_CERT_FILE=/opt/env/ssl/cacert.pem \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_SOURCE=local \
    MODEL_VERSION=$MODEL_VERSION \
    GIT_COMMIT=$GIT_COMMIT

COPY --from=builder /opt/env /opt/env

WORKDIR /app
# .dockerignore is an allow-list: only these files reach the build, never data, tests or secrets
COPY config.yaml ./
COPY src/ src/
COPY data/reference/taxi_zones.csv data/reference/
COPY models/model.joblib models/

# Fail the build, not the deploy: the API must import and the model must load in this image
RUN python -c "from src import api; api._load_model(); print('API imports and the model loads')"

# Run as a regular user, not root
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
# Healthy only when /health answers 200 (a model is loaded); 503 or no answer marks it unhealthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health', timeout=4)"

# Render sets PORT; locally it is 8000. exec: uvicorn gets the stop signal and shuts down cleanly
CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
