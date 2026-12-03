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

## Data and preprocessing

### Dataset

[Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) by
Akash Patel on Kaggle, licence CC0 (public domain): 2,240 customers of a retailer, 29 columns. The target `Response`
is 1 if the customer accepted the offer of the last campaign: 334 positives (14.9%), an imbalanced binary problem.
`AcceptedCmp1` to `AcceptedCmp5` are earlier campaigns, which is legitimate history at prediction time; no other
column is derived from the target. The raw file is tab-separated with CRLF line endings and is never modified;
everything downstream is derived from it.

### Data versions (DVC)

Git stores only the pointer `data/raw/marketing_campaign.csv.dvc` (md5 and size); the file itself lives in the
DVC cache and on a remote. To show a dataset growing over time, the raw file has two versions on the same path:

| Version | Commit | Content | Cleaned rows (positives) |
|---|---|---|---|
| v1 | `3fb208f` | the 1,683 customers enrolled before 2014-01-01 | 1,511 (250) |
| v2 | `1f9157d` | the full Kaggle file: v1 plus the 557 enrolled in 2014, every v1 line unchanged | 2,020 (294) |

v2 is a pure append, as a later data load would be. `git checkout 3fb208f -- data/raw/marketing_campaign.csv.dvc`
followed by `dvc checkout` restores v1 exactly. There are two remotes:

- `minio` (default): the `dvc` bucket of the compose stack, with every version. Its credentials are in
  `.dvc/config.local`, which is git-ignored.
- `public`: read-only, the repository's `dvc-storage` branch, used by the Quick start. It holds the current
  version only, so a reader can reproduce the code at `HEAD` without credentials.

Models are versioned in the MLflow registry, not in DVC: the registry owns versions and aliases.

### Pipeline stages

`dvc.yaml` defines two stages. Each lists the code it runs as a dependency, so a change to the cleaning code makes
the stage stale just like a change to the data or to its `params.yaml` section:

| Stage | Input | Params | Output | Metrics (in Git) |
|---|---|---|---|---|
| `prepare` | `data/raw/marketing_campaign.csv` | `cleaning` | `data/processed/customers_clean.csv` | `metrics/prepare.json` |
| `split` | `customers_clean.csv` | `split` | `data/processed/train.csv`, `holdout.csv` | `metrics/split.json` |

```powershell
.venv\Scripts\dvc repro           # re-runs only the stale stages
.venv\Scripts\dvc metrics show    # rows, positives, removed rows, split sizes
.venv\Scripts\dvc push            # outputs to the MinIO remote (stack running)
```

`data/processed/customers_clean.csv` is the preprocessed dataset of the submission. `POST /train` runs the same
code in-process on the raw file: the API mounts only `data/raw`, so training never depends on files a stage may
not have refreshed.

### Validation gate

Before any cleaning, `data/validation.py` runs nine checks on the raw data: expected columns, dtypes, row count,
missing-value share, value ranges, known categories, parseable dates, unique IDs and a binary target. If one fails,
the `prepare` stage stops, and `/train` marks its MLflow run as failed and registers nothing.

### Cleaning rules

Every rule is a pure function in `data/cleaning.py` with fixed thresholds from `params.yaml`. **No rule uses a
statistic computed from the data**, so cleaning before the split leaks nothing. Each decision was made after
profiling the real data; the numbers are from `metrics/prepare.json` (v2).

| Rule | Finding | Action | Rows |
|---|---|---|---|
| Duplicates | identical customers under different IDs | drop all but the first | 182 removed |
| Conflicting labels | pairs identical in every column except `Response` | drop both rows: a label that contradicts itself cannot be trusted | 38 removed (19 pairs) |
| Birth year | `Year_Birth` 1893, 1899, 1900 | age outside 18 to 100 at the reference date 2014-12-31 becomes missing | 3 masked |
| Income | 666,666, a placeholder 504,269 above the next value | above 200,000 becomes missing; any cut in the gap gives the same result | 1 masked |
| Marital status | `Alone`, `Absurd`, `YOLO` | `Alone` becomes `Single` (synonym); `Absurd`, `YOLO` become missing instead of guessing a status | 2 masked |
| Education | `2n Cycle`, formally Master level | kept as its own level: younger, lower income and response rate (10.8% vs 15.4%) than Master | none |
| Enrollment date | `Dt_Customer` as `DD-MM-YYYY`; 38% of values would also parse month-first | strict `%d-%m-%Y`, no guessing | none |
| Constants | `Z_CostContact`, `Z_Revenue` | dropped; `ID` stays in the file as the lineage key but is never a feature | - |

Duplicates are removed first, on the raw values: masking first would have merged one more pair of different
customers. Result: 2,240 rows become **2,020 rows with 294 positives (14.6%)**; masked values stay as missing.

### Features and statistical preprocessing

Everything that learns from data happens inside the scikit-learn pipeline, fitted on training folds only, and is
saved with the model, so `/predict` applies exactly the same transformation:

- **Seven engineered features** with fixed formulas: `total_accepted_cmp`, `total_spend`, `household_size`,
  `income_per_member`, `tenure_days` and `age` (both from the fixed reference date, never today, so a customer always
  gets the same features), and `store_share`. They replace `Year_Birth` and `Dt_Customer`; the model sees 30
  features. The first six were chosen in a feature analysis on the cleaned data (for example, `total_spend` separates
  responders better than any single spend column); `store_share` was added later after an ablation with
  cross-validation on the training split only, so the holdout never influenced a feature choice.
- **Numeric:** median imputation and standard scaling. **Categorical:** most-frequent imputation and one-hot
  encoding; categories seen fewer than 10 times in training share one "infrequent" column, and a category never
  seen in training does not make `/predict` fail. No missing-value indicators: they gave no gain in
  cross-validation.

### Train / holdout split

A customer goes to the holdout if `sha256("42:<ID>")` falls into the lowest 25% of the hash range (seed and size in
`params.yaml`). A customer's side depends only on their own ID, so it never changes between data versions: every v1
holdout customer is still in the v2 holdout, and no v1 training customer enters it. A stratified random split was
used first and rejected: after the v1 to v2 refresh, 56% of the v2 holdout customers had been v1 training customers,
so the quality gate would have scored the old champion on its own training data. The price is only approximate
stratification: v2 gives 1,550 training and 470 holdout rows (23%), with positive rates of 14.2% and 15.7%.

## Training, quality gate and registry

The requirement is not a good model but a process that raises model quality automatically and never lets it drop.
Four mechanisms do that: a candidate search on every training run, a quality gate against the current champion,
aliases in the MLflow Model Registry, and drift-triggered retraining (see Automatic retraining with Airflow).

### Training run

`POST /train` (and the CLI command `train`, which calls the same function) runs one pipeline
(`pipeline/train_pipeline.py`): raw file, validation gate, cleaning, split, candidate search, holdout evaluation,
registration, gate. All of it is one MLflow run in the experiment `campaign-response-training`.

- **Candidates** (allow-list in `modeling/candidates.py`): logistic regression, random forest (300 trees) and
  histogram gradient boosting, each with balanced class weights, plus a `DummyClassifier` baseline that is always
  trained as the reference and never selected. A request can only name candidates from this list, never a class or
  parameters, so it cannot make the server import arbitrary code.
- **Search:** for each candidate, the default parameters plus up to `n_iter - 1` random points of a small grid, all
  scored with the same stratified `cv_folds`-fold cross-validation on the training split. The candidate with the
  highest mean CV PR-AUC wins. Defaults are `n_iter` 10 and 5 folds (about three minutes); the API accepts 1 to 10
  and 3 to 10. A nested cross-validation on the training split showed that larger searches gain nothing beyond
  noise at this data size, so more accuracy has to come from data and features, not from search time.
- **Threshold:** the winner is refitted on the whole training split inside `TunedThresholdClassifierCV`, which picks
  the F1-optimal decision threshold on internal folds; the holdout is never used for it. The best threshold differs
  a lot between model families (in the analysis about 0.74 for logistic regression and 0.24 for gradient boosting),
  so it is learned and stored inside the model, never configured: `predict()` applies it and `/predict` returns it.

Every run logs to MLflow:

| Where | Content |
|---|---|
| parameters | the request and every `params.yaml` value |
| metrics | CV PR-AUC (mean, std) of the winner and of the baseline, holdout PR-AUC, ROC-AUC, F1, precision, recall, Brier score, row counts |
| nested runs | one per candidate, with its best parameters, CV scores and `selected` tag |
| artifacts | the model, `validation_report.json`, `cleaning_report.json`, `cv_results.json`, `gate_decision.json`, plots (PR and ROC curve, confusion matrix, calibration), `reference/reference_sample.csv` for drift monitoring |
| tags | lineage (below), `best_candidate`, `model_version`, the gate's verdict |

The model is saved in the skops format with an explicit list of trusted types, so loading a tampered model file
cannot execute code the way a pickle can.

### Imbalance and metric

- **Imbalance (14.6% positives after cleaning):** stratified folds, balanced class weights and the tuned threshold.
  No oversampling (SMOTE): class weights reach the same goal without an extra dependency or the risk of
  oversampling outside the training folds.
- **Primary metric: PR-AUC** (average precision). It does not depend on a threshold and stays meaningful for a rare
  positive class, where ROC-AUC looks good too easily. The baseline is the positive rate, about 0.15.
- Class weights distort the scores, so `predict_proba` is a ranking score rather than a calibrated probability;
  the calibration plot and the Brier score show how far it is off.

### Quality gate

`registry/promotion.py` is a pure function. The challenger and the current champion are both scored **on the
holdout of the current run**, so the comparison stays fair after the data version changes. The challenger is
promoted only if every check passes (limits in `params.yaml`, `gate`):

| Check | Rule | Catches |
|---|---|---|
| `floor` | PR-AUC at least max(0.30, positive rate + 0.10) | a model barely better than "nobody responds" |
| `recall` | recall at least 0.30 | a model that finds almost no responders |
| `prediction_rate` | predicted responders between 2% and 60% | a degenerate model that predicts all or nothing |
| `no_regression` | 10th percentile of the paired bootstrap PR-AUC difference (1,000 resamples) above -0.02 | a challenger that is likely worse than the champion |
| `roc_auc` | ROC-AUC at most 0.02 below the champion's | trading ranking quality for PR-AUC |

The last two need a champion; the very first model only has to pass the first three. Why a bootstrap instead of a
fixed margin: on 470 holdout rows, two models of equal quality differ in PR-AUC with a standard deviation of 0.027,
so a fixed margin decides by noise. A simulation on the training split gave these promotion rates:

| Rule | Equal model | Better model | Clearly worse model |
|---|---|---|---|
| difference at least +0.005 | 43% | 77% | 3% |
| difference at least -0.01 (lecture tolerance) | 73% | 87% | 13% |
| **bootstrap 10th percentile above -0.02** (used) | 33% | 73% | **0%** |

The chosen rule never promoted a clearly worse model and still promotes most better ones. The other limits were
calibrated so that normal models never trip them (normal models score PR-AUC at least 0.47, recall at least 0.37 and
predict 9% to 29% responders).

### Registry aliases

Every run registers a new version of `campaign-response-classifier` with the alias `challenger`. If the gate
passes, the old champion gets the alias `previous` and the new version becomes `champion`; `previous` is set
first, so a failure in between never leaves `champion` pointing at nothing. If the gate fails, the version stays
registered as `challenger` with its reasons, which documents the refused model. Each version carries the tags
`promoted` and `gate_reason`. The API always serves the version behind `champion`: it checks the alias at most once
per cache period and loads a model only when the alias points at a new version, because loading takes 4.5 to 7.5 s.
Every version stays in the registry, so a rollback is moving the alias back to `previous`.

### Lineage

Every training run is tagged so that any prediction can be traced to the exact code, data and parameters:

| Tag | Content |
|---|---|
| `git_sha` | commit the image was built from (build argument `GIT_SHA`) |
| `data_sha256` | hash of the raw file the run actually read |
| `dvc_md5` | md5 from the `.dvc` pointer, which links the file to its DVC version |
| `params_sha256` | hash of the parameters used |
| `python_version`, `requirements_sha256` | the runtime |
| `trained_by` | `api`, `bootstrap` or `airflow` |

The chain: a prediction row and its MLflow inference run carry the request ID and the model version; the model
version points to its training run; the run's tags point to the commit, the data version and the parameters.

## REST API

FastAPI app in `serving/` (app factory `create_app`, all logic in `src/`), Swagger UI at http://localhost:8000/docs.

| Method | Path | API key | Purpose |
|---|---|---|---|
| POST | `/train` | yes | train, register a challenger, run the gate, maybe promote |
| POST | `/predict` | yes | score 1 to 1,000 customers with the champion |
| GET | `/monitoring/drift` | yes | drift check on the latest logged requests (used by Airflow) |
| GET | `/model` | no | champion, challenger and previous version with holdout metrics and gate verdict |
| GET | `/health/live` | no | the process is up (the container health check) |
| GET | `/health/ready` | no | 200 only if the registry answers and a champion exists, else 503 |
| GET | `/version` | no | app version, git commit, champion version |

### `POST /train`

Every field is optional; the defaults are the ones the nested check found as good as larger searches:

```json
{"candidates": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
 "n_iter": 10, "cv_folds": 5, "seed": 42, "trained_by": "api"}
```

The response names the run, the new version, the best candidate, its threshold and holdout metrics, the champion
before and after, and the gate's verdict with its reasons. A refused challenger is a normal result (200,
`"promoted": false`). Training runs synchronously, about three minutes with the defaults; a lock lets only one
run at a time (409 for a second one), so two trainings can never race on the aliases. Missing or invalid training
data gives 503 without naming the file.

### `POST /predict`

The request is the example from the Quick start: a list of customers with the raw column names and an optional
`ID`, plus an optional `source` (`api`, `swagger`, `simulator`, `airflow`, `test`) that keeps real and simulated
traffic apart. Validation at this trust boundary is strict (`extra="forbid"`, `"5"` is not 5 and `true` is not 1)
and rejects only broken input: bounds are wide (for example `Year_Birth` 1890 to 2010), the date must be ISO
`YYYY-MM-DD`, and an unknown `Marital_Status` is accepted, because a new category is drift for the monitoring to
report, not a client error. Implausible but valid values are masked by the same per-record cleaning rules as in
training, then the champion scores them. The response holds the request ID, model name, version and alias, the
threshold, and per customer the probability and the 0/1 label.

Every request is recorded in three places:

1. **Postgres**, table `prediction_log` in the `monitoring` database: one row per customer with request ID, time,
   model version, source, ID, the 25 raw features as sent, probability and label. This is the input of the drift
   report. SQLAlchemy Core with bound parameters.
2. **MLflow**, experiment `campaign-response-inference`: one run per request with the tags `request_id`,
   `model_name`, `model_version` and `source`, the metrics `n_records`, `mean_probability`, `positive_rate`,
   `threshold`, and the artifacts `request.json` and `predictions.csv`. It is written after the response is sent,
   because it takes about 0.4 s.
3. **The JSON log line** of the request, with request ID and model version but no feature values.

Recording must never break a prediction: if the database or MLflow fails, the scores are still returned and the
failure is logged by type and code only (an SQLAlchemy message would quote the customer data).

### Security and errors

- **API key** in the header `X-API-Key` for every endpoint that trains, predicts or reads logged data, read from a
  Docker secret and compared with `hmac.compare_digest` (constant time). A missing and a wrong key get the same 401.
  The API refuses to start with a key shorter than 32 characters.
- **Limits against abuse:** at most 1,000 records per prediction, a drift window of at most 10,000 rows, and
  training effort capped by `n_iter` and `cv_folds`; candidate names come from the allow-list only.
- **Request ID:** every response carries `X-Request-ID` (the caller's, if it is at most 64 safe characters, else a
  new random one); it is
  the correlation ID of every log line and the name of the inference run, so one request can be followed through
  the API log, the database and MLflow.
- **Errors** never contain a traceback: an unexpected error returns `{"detail": "internal server error",
  "request_id": ...}` and the details go to the log under that ID.
- The container runs read-only, without Linux capabilities and without privilege escalation; only `/tmp` is
  writable.

## Monitoring and drift

The drift check (`monitoring/`) compares the latest requests with the data the current champion was trained on:

- **Reference:** `reference/reference_sample.csv`, the cleaned training rows logged by the champion's own training
  run. After every promotion the comparison automatically follows the new champion.
- **Current:** the latest `window` rows of `prediction_log` (default 500), passed through the same per-record
  cleaning as the reference, so outliers that training masked do not show up as drift.
- **Method:** an Evidently `DataDriftPreset` over the 25 raw features with an explicit method per column:
  Jensen-Shannon distance for categorical and low-cardinality columns (education, marital status, children, flags),
  Wasserstein distance for the others. A column drifts at a distance of 0.2 or more.
- **Retraining rule:** recommended when at least 3 of the 25 columns drift and the window holds at least 200 rows
  (`params.yaml`, `monitoring`). The values come from a calibration with 1,440 Evidently reports on the real data:
  Evidently's default threshold of 0.1 flagged 21% of the columns of 200 undrifted rows. With the chosen values,
  0 of 60 undrifted windows of 200 or 400 rows raised an alarm, and 60 of 60 realistic five-column shifts did; a
  single shifted column is reported but does not trigger retraining.
- **Result:** every check with data is logged as an MLflow run in the experiment `campaign-response-monitoring` with
  the full HTML report. The summary (drifted columns, distance per column, `retrain_recommended` and a readable
  reason) is the response of `GET /monitoring/drift`.

### Dashboard

The Streamlit dashboard (http://localhost:8501) shows the model versions with their metrics, the recent
predictions with the predicted responder rate over time, and the drift check with the embedded Evidently report.
It runs the same drift service as the API directly (a button starts a check, with a window of your choice).
Three buttons send 200 simulated customers each through `POST /predict`, with raw values exactly as a client would
send them. The last column is measured through that path, 20 samples of 200 rows each:

| Button | Traffic | Retraining recommended |
|---|---|---|
| `normal 200` | random customers from the raw file, unchanged | 0 of 20 |
| `drifted 200` | the calibration's shift: income x1.3, 8 years younger, recency +20 days, wine spend x0.7, enrolled 180 days later | 20 of 20 |
| `late 200` | only customers enrolled in 2014 (missing from data v1); no value changed, natural drift | 20 of 20 |

The app file is a thin layer: it only lays out what `monitoring/dashboard.py` returns, and is tested with
Streamlit's `AppTest` like the rest of the code.

## Automatic retraining with Airflow

Model quality is kept up without manual steps: when the incoming customers drift away from the data the champion
was trained on, a new model is trained, and it replaces the champion only if the quality gate accepts it.

```
Airflow DAG (daily)          REST API                             MLflow
check_drift  --------------> GET /monitoring/drift --- report --> campaign-response-monitoring
decide: retrain_recommended?
  yes: retrain ------------> POST /train  --- gate -------------> champion / challenger aliases
  no:  skip_training
log_outcome
```

- **Drift check:** `GET /monitoring/drift` on the last 500 logged requests; retraining is recommended when at least
  3 of the 25 features drift in a window of at least 200 rows (see Monitoring and drift).
- **Training and gate:** `POST /train` with `"trained_by": "airflow"`; the new version becomes champion only if the
  quality gate passes (see Quality gate).
- **Schedule and failures:** the DAG `campaign_response_retraining` runs daily without catch-up, and its tasks
  retry twice after 5 minutes. `retrain` alone has no retries: a retry after a timeout could start a second
  training while the first one is still running. `log_outcome` runs after either branch and logs the gate's
  verdict.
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

## Quality, CI and security

### Code quality rules

| Rule | Tool and setting | Current state |
|---|---|---|
| PEP8, at most 1% errors | Flake8, line length 120, complexity limit 10 (`.flake8`); CI also prints the error ratio | 0 errors in 12,690 Python lines |
| Type hints, Pyright on `src/` | gentle strict mode (the course's block, verbatim in `pyproject.toml`) and standard mode (`pyrightconfig.standard.json`) | 0 errors in both |
| Coverage at least 95% | `coverage` with branch coverage, measured over `src`, `tests`, `tools` and `streamlit_app` (test code counts too), `fail_under = 95` | 100.0% (801 tests) |
| Exact versions | `requirements.txt` (runtime) and `requirements-dev.txt` are lockfiles compiled with `uv pip compile`, every package pinned; `docker/mlflow/requirements.txt` pins the additions to the MLflow image, installed with `--no-deps` and checked with `pip check` | |

Every exception, each with its reason on the same line:

| Where | Exception | Reason |
|---|---|---|
| `src/campaign_response/bootstrap.py:86` | `# pragma: no cover` | the `if __name__ == "__main__":` guard; `main()` itself is tested |
| `src/campaign_response/serving/main.py:114` | `# pragma: no cover` | the same guard |
| `tools/run_stage.py:13` | `# noqa: E402` | the import must come after the `sys.path` change above it |

There is no `omit` and no `exclude_lines`. The Airflow DAG is outside the coverage measurement: Airflow is not
installed in the project's environment (its image pins hundreds of packages), so the DAG cannot be imported by the
tests. It holds no logic of its own (every decision is made by the API, which is tested), Flake8 checks it, and it
was verified by running the full loop in the stack: drift, retraining and promotion by the DAG.

Run the checks locally (with the venv activated):

```powershell
pre-commit install          # pre-commit, commit-msg and pre-push hooks
flake8
pyright; pyright -p pyrightconfig.standard.json
coverage run -m pytest; coverage report
```

### Git workflow and hooks

- **Commit format** (as taught in class): `keyword: Summary` of at most 80 characters, a body that explains why, a
  `References: MLS-<number>` line and `Signed-off-by` last. `tools/check_commit_msg.py` checks it in the
  `commit-msg` hook and in CI.
- **Branches:** after the initial commit, each phase on its own feature branch, merged into `main` through a pull
  request with a merge commit, so the branch history is kept.
- **`main` is protected** by a ruleset: changes only through a pull request, merge commits only, all seven CI checks
  must pass on an up-to-date branch, no force push, no deletion.
- **pre-commit hooks:** on every commit large-file, merge-conflict, YAML / TOML / JSON, whitespace and line-ending
  checks, private-key detection and gitleaks (secrets), Flake8, both Pyright modes, the test suite with coverage and
  the 95% gate; on `commit-msg` the format check; on `pre-push` a build of the app image.

### GitHub Actions

| Workflow | Job | What it does |
|---|---|---|
| `ci.yaml` (every push, PRs to `main`) | `lint` | Flake8 and the PEP8 error ratio |
| | `typecheck` | Pyright in both modes |
| | `test` | the test suite with coverage, the 95% gate, the report in the job summary |
| | `commit-messages` | the format check over every commit of the push or PR |
| | `pre-commit` | all hooks on all files |
| | `compose` | validates `docker-compose.yaml` and starts MinIO, its init job, Postgres and MLflow until healthy |
| `docker.yaml` (PRs to `main`, pushes to `main`) | `docker-build` | builds the app and MLflow images, smoke-tests the app image (runs, not as root), scans both with Trivy, and on `main` pushes the app image to GHCR |
| `audit.yaml` (every push, PRs, weekly) | `dependency-audit` | pip-audit on the three lockfiles |

All actions are pinned by commit SHA, and event values reach shell scripts only through environment variables
(no script injection).

### Security scanning and hardening

- **Dependencies:** pip-audit checks the three lockfiles against known vulnerabilities on every push and weekly, so
  an advisory published after a merge is still caught; GitHub's Dependabot alerts watch the same files.
- **Images:** Trivy scans both images; a fixable HIGH or CRITICAL finding fails the build. Findings without a fixed
  release do not block, because nothing can be done about them yet. Accepted findings are documented in
  `security/openvex.json`: CVE-2025-47273 (setuptools) is `not_affected`, because the only copy is the one pip
  vendors, without the vulnerable code.
- **Base images** are pinned by digest and get the Debian security updates of the build day.
- **Secrets:** gitleaks and private-key detection before every commit; credentials only as Docker secrets.
- **Containers:** the app containers run as a non-root user, read-only, without Linux capabilities and without
  privilege escalation. Every service has a memory and a process limit, set to about twice its measured peak, so a
  runaway service cannot take down the host.

## Use of AI

The project was built with Claude Code (Anthropic), an AI coding assistant, as a pair programmer:

- **What for:** turning the lecture material and the requirements into a checklist, the architecture and an
  increment plan; profiling the data and proposing cleaning rules, thresholds and gate limits with the numbers behind
  them; writing code and tests; drafting commit messages and this README; debugging the running stack; reviewing
  security advisories.
- **How:** in small increments of one function, endpoint or config with its tests. For each one the assistant
  proposed and explained the change; the developer reviewed it, made every decision (for example each cleaning rule
  only after seeing the data profile, the DVC remote, the public repository) and ran every `git`, `dvc` and `gh`
  command. Every increment had to pass the hooks (tests, coverage, Flake8, Pyright) before it was committed.
- **Checks on the AI's output:** numbers in this README come from the code, `params.yaml` and the metrics files, not
  from the plan, and the Quick start was tested on a fresh clone with empty volumes, which found two errors that
  were fixed.

## Deviations from the listed tools

The required tools are all used. Where the solution differs from the lecture pattern, the function is kept:

| Deviation | Reason |
|---|---|
| The Docker image build runs in the `pre-push` hook, not on every commit | a build takes minutes; on every commit it would push developers to skip hooks. CI builds and scans the images for every pull request to `main` |
| Pipelines are built from MLflow tracking, models and the registry, not MLflow Recipes | MLflow 3 no longer contains Recipes (formerly MLflow Pipelines); MLflow Projects would duplicate the environment the Docker image already pins |
| Models are versioned in the MLflow registry, not in DVC (as in the lab) | one owner for model versions and aliases; DVC versions the data |
| Registry alias `champion` instead of the lecture's `production` | the champion/challenger naming matches what the gate does; the mechanism is the same |
| Airflow runs as one `airflow standalone` container with the simple auth manager | the multi-container setup with the FAB auth manager does not fit a laptop next to the rest of the stack; the UI listens on 127.0.0.1 only (see Credentials) |
| The DAG calls the API over HTTP instead of importing the training code | keeps the DAG a thin layer and the Airflow image stock, without dependency conflicts |
| The Airflow DAG is outside the coverage measurement | Airflow is not installed in the project environment; the DAG has no logic of its own (see Code quality rules) |

## Known issues and follow-ups

Accepted limitations:

- **Unfixed OS findings in the images:** the Debian base images contain HIGH findings for which Debian has no fixed
  release yet (53 per image at the last full scan). Trivy reports them but does not block; they are fixed by the next
  build once Debian publishes the fix.
- **Training runs inside the API process.** `/train` takes about three minutes of CPU, and the API runs one worker
  because the training lock and the model cache are per process. Predictions are still served meanwhile (endpoints
  run in a thread pool), but a job queue would be the production design.
- **One shared API key, no TLS:** enough for a stack that listens on 127.0.0.1 only; a deployment would need user
  accounts and HTTPS.
- **Drift is a proxy signal.** Labels for new customers never arrive, so model performance in production cannot be
  measured; the drift check watches the inputs only, and the predicted responder rate is shown on the dashboard
  but not tested for drift.
- **Scores are not calibrated probabilities** because of the class weights (see Imbalance and metric).
- **The public DVC remote holds only the current data version.** Data v1 is on the MinIO remote of the stack that
  created it. Since the cut copies lines byte for byte, a reader can recreate v1 from the full file with
  `write_enrolled_before()` in `data/versions.py` (cut-off 2014-01-01); its md5 then matches the v1 pointer.

Follow-ups that were planned but left out for time:

- `POST /model/rollback` to move `champion` back to `previous` in one call; today a rollback is moving the alias in
  the MLflow UI.
- An end-to-end CI job that starts the whole stack and runs the API smoke test; the `compose` job starts storage and
  MLflow only.
- A weekly Trivy scan of the published image, like the weekly dependency audit, so new OS advisories are caught
  between builds.
