# mlsecops-campaign-response

MLSecOps semester project (Óbuda University, MSc Data Science, 2026/27/1).

Predicts which customers will accept the next marketing campaign offer (`Response`, binary classification)
on the Kaggle *Customer Personality Analysis* dataset (CC0). The project is an end-to-end MLOps system:

- data versioning with DVC
- experiment tracking and model registry with MLflow, using a champion/challenger quality gate
- a FastAPI REST API with `train` and `predict` endpoints
- drift monitoring with Evidently and Streamlit
- scheduled retraining with Airflow
- the whole system starts with a single `docker compose up`

> Work in progress. Full documentation will follow in this README.

## Getting started

Requirements: Docker Desktop with Compose v2, Git, and Python 3.12 for DVC.

1. Clone the repository and install the development tools, which include DVC:

   ```powershell
   git clone https://github.com/bencetaskai/mlsecops-campaign-response.git
   cd mlsecops-campaign-response
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-dev.txt
   ```

2. Create the secrets: copy `secrets_example` to `secrets` and put your own value into every file; the README in
   that folder shows how to generate them.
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

| Service | URL |
|---|---|
| REST API, Swagger UI | http://localhost:8000/docs |
| Monitoring dashboard (Streamlit) | http://localhost:8501 |
| MLflow | http://localhost:5500 |
| Airflow | http://localhost:8080 |

All ports listen on 127.0.0.1 only.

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

## Known issues

- **Merge commit of PR #1 (`6770d78`) breaks the commit format.** GitHub's merge button re-wrapped the message
  body at 72 characters, splitting the `References:` and `Signed-off-by:` lines. The `commit-messages` CI job
  caught it on the push to `main`. `main` is protected against force pushes and was not rewritten. Since then,
  PRs are merged with `gh pr merge --merge --body-file`, using a message file checked by
  `tools/check_commit_msg.py` beforehand; the PR template describes the procedure.
