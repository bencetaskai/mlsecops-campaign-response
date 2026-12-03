# secrets_example

Placeholders only. These values are **not** used by anything.

Docker Compose reads the real values from `secrets/` (git-ignored), with the same file names. Create the folder and
fill every password and key with a random value in one go (from the repository root, with the venv from the Quick
start):

```powershell
Copy-Item -Recurse secrets_example secrets
Remove-Item secrets\README.md
.venv\Scripts\python -c "import pathlib, secrets; [pathlib.Path('secrets', f).write_text(secrets.token_hex(24)) for f in ('api_key.txt', 'airflow_admin_password.txt', 'airflow_db_password.txt', 'minio_root_password.txt', 'mlflow_db_password.txt', 'mlflow_s3_secret_key.txt', 'monitoring_db_password.txt', 'postgres_password.txt')]"
```

`minio_root_user.txt` keeps its example value `crp-admin`, a user name rather than a secret.

Python writes plain UTF-8 without a newline; PowerShell's `>` would write UTF-16, which the services cannot read.
The values are 48 hexadecimal characters, which satisfies every rule below and is safe in connection URLs and
shell arguments. If you set a value by hand, keep to letters and digits and mind the rules:

| File | Used by | Rule |
|---|---|---|
| `api_key.txt` | `X-API-Key` header of `/train`, `/predict`, `/monitoring/drift`; Airflow's API connection | at least 32 characters, or the API refuses to start |
| `airflow_admin_password.txt` | Airflow UI login of the user `airflow_admin` | |
| `minio_root_user.txt`, `minio_root_password.txt` | MinIO admin (console at http://localhost:9001, `minio-init`) | user at least 3, password at least 8 characters |
| `mlflow_s3_secret_key.txt` | MinIO user `mlflow`, limited to the `mlflow` bucket | at least 8 characters |
| `postgres_password.txt` | Postgres superuser | |
| `mlflow_db_password.txt`, `airflow_db_password.txt`, `monitoring_db_password.txt` | one Postgres user per service | no `@`, `:` or `/`: MLflow puts its password into a URL as is |

Postgres sets its passwords only when its volume is first created: changing one of the four Postgres passwords later
needs `docker compose down -v` (which deletes the data) or an `ALTER USER` inside the database. The MinIO and API
values are read again on every start.
