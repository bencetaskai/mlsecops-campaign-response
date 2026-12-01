# syntax=docker/dockerfile:1
# Shared image for api, model-bootstrap and streamlit. Build from the repo root:
#   docker build -f docker/app.Dockerfile -t campaign-response-app .

# Pinned by digest; the tag is only for readability.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# The app user has no home directory, so matplotlib's font cache goes to /tmp instead of a warning on every start.
# MLflow writes plain text beside the JSON logs: a "View run" URL at the end of every run (one per /predict request),
# a progress bar for every artifact download (the champion model) and a hint for coding agents. All three are off.
# DO_NOT_TRACK switches off Evidently's usage telemetry (only its UI service sends any; set anyway).
# MLflow's HTTP retries: the defaults (7 retries, backoff factor 2, 120 s timeout) make every call wait 262 s when
# MLflow is down (measured), so /health/ready and /predict would hang for minutes before answering 503. Two retries
# still ride out an MLflow restart; 30 s is ample for our largest upload, the 5 MB drift report.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MPLCONFIGDIR=/tmp/matplotlib \
    MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT=true \
    MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false \
    MLFLOW_DISABLE_AGENT_HINT=true \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
    MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=1 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=30 \
    DO_NOT_TRACK=1

WORKDIR /app

# Debian security fixes published after the base image was built (Trivy reports them as fixable HIGH findings).
# The digest pins the starting point; the upgrade takes the fixes of the build day.
RUN apt-get update \
    && apt-get upgrade --yes --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# The base image's pip has known vulnerabilities; same version as in requirements-dev.txt.
RUN --mount=type=cache,target=/root/.cache/pip pip install pip==26.3

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY requirements.txt .
# The pip cache lives in a BuildKit cache mount, not in a layer: the image stays as small as with --no-cache-dir,
# but after a requirements change only new packages are downloaded.
RUN --mount=type=cache,target=/root/.cache/pip pip install --requirement requirements.txt

# Owned by root: the app user can read the code but not modify it. params.yaml travels with the code it was
# tested with; the raw data does not (DVC versions it, compose mounts it read-only).
COPY params.yaml .
COPY src/ src/
# The dashboard: a thin layer over src/, run from /app where Streamlit finds .streamlit/config.toml.
COPY .streamlit/ .streamlit/
COPY streamlit_app/ streamlit_app/

ARG GIT_SHA=unknown
# Also as an environment variable: training runs read it for their git_sha lineage tag.
ENV GIT_SHA=${GIT_SHA}
LABEL org.opencontainers.image.title="campaign-response" \
      org.opencontainers.image.source="https://github.com/bencetaskai/mlsecops-campaign-response" \
      org.opencontainers.image.revision="${GIT_SHA}"

USER app

CMD ["python", "-m", "campaign_response"]
