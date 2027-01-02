# shellcheck shell=bash
# Sourced by the scripts in this directory: a temporary Compose project with its
# own name, ports, passwords and volumes. It never uses .env, the project
# "army-aft" or that project's database, and it is deleted at the end.

set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=$PWD
trap 'echo "Failed: ${BASH_SOURCE[0]} line $LINENO" >&2' ERR

# Variables of the caller's shell would take precedence over the file below.
for name in $(compgen -e | grep -E '^(AFT_|PG|ANTHROPIC_|CLAUDE_|COMPOSE_|POSTGRES_)' | grep -v '^AFT_CI_'); do
    unset "$name"
done

PYTHON=$PWD/backend/.venv/bin/python
[[ -x $PYTHON ]] || { echo "Missing backend/.venv. Run: (cd backend && uv sync --locked)" >&2; exit 1; }

PROJECT="aft-ci-$$"
WORK=$(mktemp -d)
ENV_FILE=$WORK/env

free_port() { "$PYTHON" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
password() { "$PYTHON" -c 'import secrets; print(secrets.token_hex(24))'; }

(
    umask 077
    cat > "$ENV_FILE" <<EOF
PGHOST=127.0.0.1
PGPORT=$(free_port)
PGDATABASE=aft
PGUSER=aft_app
PGPASSWORD=$(password)
AFT_DB_ADMIN_USER=aft_admin
AFT_DB_ADMIN_PASSWORD=$(password)
AFT_WEB_PORT=$(free_port)
ANTHROPIC_API_KEY=
EOF
)

COMPOSE=(docker compose --project-name "$PROJECT" --env-file "$ENV_FILE" -f compose.yaml -f ci/compose.images.yaml)

cleanup() {
    local status=$?
    trap - EXIT ERR
    cd "$ROOT"
    if ((status != 0)); then
        "${COMPOSE[@]}" --profile app logs --no-color --tail 60 >&2 || true
    fi
    # -v is safe here: only the volumes of this project, which was created above.
    "${COMPOSE[@]}" --profile app --profile tools down -v --timeout 5 >/dev/null 2>&1 \
        || { echo "Could not remove the temporary project $PROJECT" >&2; status=1; }
    rm -rf "$WORK"
    exit "$status"
}
trap cleanup EXIT
