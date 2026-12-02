# mlsecops-campaign-response

MLSecOps semester project (Óbuda University, MSc Data Science, MLSecOps 2026/27/1).

The system predicts which customers will accept the next marketing campaign offer (`Response`, binary
classification) on the Kaggle *Customer Personality Analysis* dataset (CC0, 2,240 customers, 14.9% positive).
Model quality itself is not the goal. The goal is the process around the model: quality is raised automatically
and never allowed to drop, and every step is versioned, tested and reproducible. The project is an end-to-end
MLOps system:

- data versioning with DVC
- experiment tracking and model registry with MLflow, using a champion/challenger quality gate
- a FastAPI REST API with `train` and `predict` endpoints
- drift monitoring with Evidently and Streamlit
- scheduled retraining with Airflow
- the whole system starts with a single `docker compose up`

## What the system does

1. **Versions the data** with DVC: the raw CSV and the processed outputs of the `prepare` and `split` stages.
2. **Cleans the data** with one shared code path, used for training, for prediction and for drift checks, so
   training and serving cannot drift apart.
3. **Trains candidate models** through `POST /train` and tracks every run in MLflow (experiment
   `campaign-response-training`, one nested run per candidate).
4. **Registers the best candidate** in the MLflow Model Registry with the alias `challenger`.
5. **Promotes it to `champion` only if a quality gate accepts it** on the same holdout as the current champion.
   This is the "improve automatically, never degrade" requirement.
6. **Serves the champion** through `POST /predict`, and logs every request and prediction to Postgres and to MLflow
   (experiment `campaign-response-inference`).
7. **Compares live requests with the training data** in an Evidently drift report, shown in a Streamlit dashboard.
8. **Retrains on drift:** an Airflow DAG asks the API for the drift status every day and calls `POST /train` when
   retraining is recommended.

In the terms of the MLOps maturity levels from the lectures: training runs automatically (schedule, drift trigger,
quality gate), which is level 1 (continuous training); the pipeline code is tested and built into images by
GitHub Actions, and monitoring triggers retraining, which are the level 2 elements. Deploying a new image stays a
manual `docker compose up --build` (continuous delivery, not deployment).

## Architecture

```mermaid
flowchart LR
    subgraph host["Developer machine"]
        dev["git / dvc CLI"]
        browser["Browser"]
    end

    subgraph compose["docker compose up"]
        pg[("postgres<br/>DBs: mlflow, airflow, monitoring")]
        minio[("MinIO (S3)<br/>buckets: mlflow, dvc")]
        init["minio-init<br/>(one-shot: buckets, user)"]
        mlflow["mlflow<br/>tracking + registry :5500"]
        api["api (FastAPI)<br/>:8000 /train /predict<br/>/monitoring/drift"]
        boot["model-bootstrap<br/>(one-shot: first champion)"]
        st["streamlit<br/>dashboard :8501"]
        af["airflow<br/>retraining DAG :8080"]
    end

    dev -- "dvc push / pull" --> minio
    dev -- "git push" --> gh["GitHub Actions + GHCR"]
    browser --> api & st & mlflow & af
    init --> minio
    mlflow -- "backend store" --> pg
    mlflow -- "artifact store" --> minio
    api -- "runs, artifacts,<br/>registry aliases" --> mlflow
    api -- "prediction log" --> pg
    api -- "reads data/raw (read-only mount)" --> data[("./data")]
    boot -- "POST /train once,<br/>if no champion" --> api
    st -- "prediction log" --> pg
    st -- "simulated traffic" --> api
    st -- "model info,<br/>reference sample" --> mlflow
    af -- "GET /monitoring/drift<br/>POST /train" --> api
    af -- "metadata" --> pg
```

The three flows through it:

- **Training:** `POST /train` loads the raw data, cleans and splits it, cross-validates the candidates, logs a parent
  run with one nested run per candidate, registers the best model as `challenger`, scores challenger and champion
  on the same holdout, and moves the `champion` alias only if the gate passes (the old champion becomes
  `previous`).
- **Prediction:** `POST /predict` validates the records with Pydantic, runs the same cleaning and feature code,
  scores them with the champion and returns probabilities and labels. Every request and prediction is stored in the
  `prediction_log` table and as an MLflow inference run.
- **Monitoring:** the drift check compares the latest logged requests with the champion's own training sample in
  Evidently, logs the report to MLflow (experiment `campaign-response-monitoring`) and returns a summary with
  `retrain_recommended`. The API exposes it as `GET /monitoring/drift` for the Airflow DAG; the dashboard runs the
  same `src/` service directly and shows the full report.

### Services

| Service | Image | Role | Host port |
|---|---|---|---|
| `postgres` | `postgres:16.16-alpine` | one database per user: MLflow backend store, Airflow metadata, prediction log | none |
| `minio` | MinIO | S3 storage: MLflow artifacts (bucket `mlflow`), DVC remote (bucket `dvc`) | 9000 (S3), 9001 (console) |
| `minio-init` | MinIO | one-shot: creates the buckets and a MinIO user for MLflow limited to its bucket | none |
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.18.0` + drivers (`docker/mlflow.Dockerfile`) | tracking server and model registry, proxies artifact access | 5500 |
| `api` | app image (`docker/app.Dockerfile`) | REST API: `/train`, `/predict`, `/monitoring/drift`, `/model`, `/health/live`, `/health/ready`, `/version` | 8000 |
| `model-bootstrap` | app image | one-shot: trains the first champion if the registry has none, then exits | none |
| `streamlit` | app image | monitoring dashboard with the Evidently report and buttons for simulated traffic | 8501 |
| `airflow` | `apache/airflow:3.4.0-python3.12` (stock) | `airflow standalone` with the daily retraining DAG | 8080 |

Design choices behind the layout:

- **One app image for `api`, `model-bootstrap` and `streamlit`.** One pinned `requirements.txt`, one CI build, and
  the same `src/` code everywhere; each service only sets a different command.
- **All business logic lives in `src/campaign_response/`.** The Streamlit app (`streamlit_app/app.py`) and the DAG
  (`airflow/dags/`) are thin layers that only call into it or into the API.
- **Airflow runs the stock image and talks to the API over HTTP only.** Installing MLflow, scikit-learn and
  Evidently into the Airflow image would fight with the hundreds of packages Airflow pins.
- **Every image is pinned by digest, and every long-running service has a health check.** `depends_on` waits for
  health (or for a one-shot job to finish), so `docker compose up` starts the services in the right order.
- **Passwords and keys are Docker secrets** read from `secrets/` (git-ignored), never environment variables. All
  ports listen on 127.0.0.1 only, and Postgres has no host port at all.

## Quick start

Requirements: Docker Desktop with Compose v2, Git, and Python 3.12 for DVC.

1. Clone the repository and install the development tools, which include DVC:

   ```powershell
   git clone https://github.com/bencetaskai/mlsecops-campaign-response.git
   cd mlsecops-campaign-response
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-dev.txt
   ```

   `py -3.12` picks Python 3.12 even when a newer version is the default `python`; the lockfile is pinned for 3.12.

2. Create the secrets: copy `secrets_example` to `secrets` and fill every file with a random value.
   [`secrets_example/README.md`](secrets_example/README.md) has the three commands that do both, and the rules for
   values you choose yourself.
3. Fetch the raw data, the exact version this code was built with:

   ```powershell
   .venv\Scripts\dvc pull -r public data/raw/marketing_campaign.csv.dvc
   ```

   The `public` remote is read-only and needs no credentials: DVC downloads the file from the repository's
   `dvc-storage` branch and checks it against the md5 in the `.dvc` file. (The default remote, MinIO, runs inside
   the stack and starts empty on a new machine.) Alternatively, download `marketing_campaign.csv` from
   [Kaggle](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) into `data/raw/`;
   `dvc status data/raw/marketing_campaign.csv.dvc` then confirms it is the same file.
4. Start everything:

   ```powershell
   docker compose up -d
   ```

   The first start builds the images; then the one-shot `model-bootstrap` job trains the first champion (about
   three minutes). `docker compose ps` shows every service as healthy, and `model-bootstrap` as exited (0).

5. Open the user interfaces:

   | Service | URL |
   |---|---|
   | REST API, Swagger UI | http://localhost:8000/docs |
   | Monitoring dashboard (Streamlit) | http://localhost:8501 |
   | MLflow | http://localhost:5500 |
   | Airflow | http://localhost:8080 (user `airflow_admin`) |
   | MinIO console | http://localhost:9001 |

6. Try a prediction: in Swagger, click *Authorize* and enter the key from `secrets/api_key.txt` (header
   `X-API-Key`), then run `POST /predict` with this example customer:

   ```json
   {"records": [{"Year_Birth": 1970, "Education": "Graduation", "Marital_Status": "Married", "Income": 58138.0,
     "Kidhome": 0, "Teenhome": 1, "Dt_Customer": "2013-09-04", "Recency": 58, "MntWines": 635, "MntFruits": 88,
     "MntMeatProducts": 546, "MntFishProducts": 172, "MntSweetProducts": 88, "MntGoldProds": 88,
     "NumDealsPurchases": 3, "NumWebPurchases": 8, "NumCatalogPurchases": 10, "NumStorePurchases": 4,
     "NumWebVisitsMonth": 7, "AcceptedCmp3": 0, "AcceptedCmp4": 0, "AcceptedCmp5": 0, "AcceptedCmp1": 0,
     "AcceptedCmp2": 0, "Complain": 0}]}
   ```

   The dashboard's traffic buttons send batches of normal or drifted customers the same way.

`docker compose down` stops the stack and keeps the data in the named volumes; `docker compose down -v` also
deletes the volumes, so the next start trains a new first champion.

### Repository layout

```
src/campaign_response/   all business logic (data, features, modeling, registry, pipeline, serving,
                         monitoring, simulation, storage) plus the CLI used by the DVC stages
tests/                   pytest suite, mirrors src/; counted in coverage
streamlit_app/app.py     thin Streamlit layer over monitoring/dashboard.py
airflow/dags/            thin retraining DAG, talks to the API over HTTP
docker/                  Dockerfiles and start scripts of the services
data/, dvc.yaml          DVC-tracked data and the prepare / split stages (params in params.yaml)
metrics/                 DVC metrics of the stages
security/                OpenVEX statement for the image scan
tools/                   commit message checker, DVC stage runner
.github/workflows/       CI (lint, types, tests, commit format, pre-commit, build), image build + scan, audit
secrets_example/         templates for the Docker secrets
```

## Automatic retraining loop

Model quality is kept up without manual steps: when the incoming customers drift away from the data the champion
was trained on, a new model is trained, and it replaces the champion only if the promotion gate accepts it.

```
Airflow DAG (daily)          REST API                             MLflow
check_drift  --------------> GET /monitoring/drift --- report --> campaign-response-monitoring
decide: retrain_recommended?
  yes: retrain ------------> POST /train  --- gate -------------> champion / challenger aliases
  no:  skip_training
log_outcome
```

- **Drift check:** the last 500 logged requests, cleaned like the training data, against the champion's own
  training sample, per feature with Evidently. Retraining is recommended when at least 3 of the 25 features drift
  (distance >= 0.2) and the window holds at least 200 requests. These values come from a calibration on the real
  data and live in `params.yaml` (`monitoring`).
- **Training and gate:** `POST /train` trains the candidates and registers the best as challenger; it becomes
  champion only if it passes the sanity floors and a paired bootstrap on the holdout does not show it clearly
  worse than the current champion (10th percentile of the PR-AUC difference above -0.02; `params.yaml`, `gate`).
- **The DAG is a thin layer:** every decision is made by the API. Airflow talks to it over HTTP only, so the
  stock Airflow image runs without any of the project's dependencies.

### Running it

1. Start the stack (`docker compose up -d`) and open http://localhost:8080. Log in as `airflow_admin` with the
   password from `secrets/airflow_admin_password.txt`.
2. Send drifted traffic, e.g. with the "drifted 200" button of the Streamlit dashboard (http://localhost:8501).
3. Unpause the DAG `campaign_response_retraining`. Like every new DAG it starts paused; unpausing runs it once
   for the latest day. The run shows the branch it took, and `log_outcome` the gate's verdict.

### Credentials

`docker/airflow/start.sh` takes every credential from Docker secrets before starting Airflow: the database
password, the API key (as the password of the `campaign_api` connection, masked in task logs and not listed in
the UI) and the UI admin password. None of them appears in `docker inspect`, the compose file or the logs.

Airflow runs as one `airflow standalone` container, which always uses Airflow's *simple auth manager*; the login
page notes that it is meant for development. The start script writes the admin password from the secret into
its password file, so Airflow neither generates nor prints one. A production setup would run Airflow's
components as separate containers with the FAB auth manager (hashed passwords in the database); here one
container keeps the stack within a laptop's memory, and the UI listens on 127.0.0.1 only.
