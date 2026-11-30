#!/bin/bash
# Starts Airflow standalone (or, with arguments, a command) with every credential taken from the Docker secrets.
# The values go into environment variables of this process tree only, so they appear neither in `docker inspect`
# nor in process arguments, and Airflow neither generates nor prints a password.
set -euo pipefail

secret() {
    tr -d '\r\n' < "/run/secrets/$1"
}

# Through stdin, not argv: arguments are visible to every process in the container.
url_quote() {
    python -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.stdin.read(), safe=""))'
}

db_password=$(secret airflow_db_password | url_quote)
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="postgresql+psycopg2://airflow:${db_password}@postgres:5432/airflow"

# The DAG's connection to the REST API, with the API key as its password: Airflow masks connection passwords in
# task logs, and connections from the environment are not listed in the UI.
AIRFLOW_CONN_CAMPAIGN_API=$(secret api_key | python -c '
import json, sys
print(json.dumps({"conn_type": "http", "host": "api", "port": 8000, "schema": "http", "password": sys.stdin.read()}))
')
export AIRFLOW_CONN_CAMPAIGN_API

# Standalone runs its components as child processes; they must sign and accept the same task tokens. A new
# secret per start is enough: tokens live for minutes, and nothing stored depends on it.
AIRFLOW__API_AUTH__JWT_SECRET=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
AIRFLOW__API__SECRET_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
export AIRFLOW__API_AUTH__JWT_SECRET AIRFLOW__API__SECRET_KEY

# Standalone always uses the simple auth manager, which reads passwords from a JSON file and generates (and
# prints) one for any configured user missing there. Writing the admin's password from the secret first leaves it
# nothing to generate. The file lives on the /tmp tmpfs, readable by this user only.
passwords_file="${AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE:?set in docker-compose.yaml}"
admin_user="${AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS%%:*}"
mkdir -p "$(dirname "$passwords_file")"
(
    umask 077
    secret airflow_admin_password | ADMIN_USER="$admin_user" python -c '
import json, os, sys
print(json.dumps({os.environ["ADMIN_USER"]: sys.stdin.read()}))
' > "$passwords_file"
)

# With arguments, run that command in the same environment instead, e.g. the Airflow CLI next to the server:
#   docker compose exec airflow bash /opt/campaign-response/start.sh airflow dags list
if [ "$#" -gt 0 ]; then
    exec "$@"
fi
exec airflow standalone
