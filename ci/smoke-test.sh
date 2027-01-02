#!/usr/bin/env bash
# Runs the built images together and asks questions through Nginx (AFT-026). The
# database, retrieval and embedding model are real; the text is synthetic and the
# language model is MockProvider, so nothing can cost money.
# Usage: ci/smoke-test.sh API_IMAGE WEB_IMAGE
export AFT_CI_API_IMAGE=$1 AFT_CI_WEB_IMAGE=$2
source "$(dirname "$0")/temporary-stack.sh"

"${COMPOSE[@]}" up -d --wait db
"${COMPOSE[@]}" run --rm api python -m backend.vector_store migrate
"${COMPOSE[@]}" run --rm models

# The checkpoint is made here because the image has no ingestion tools. The image's
# own command then stores it.
mkdir "$WORK/data"
PYTHONPATH=backend/src:backend/tests "$PYTHON" ci/make_checkpoint.py "$WORK/data"
chmod -R a+rX "$WORK" && chmod 600 "$ENV_FILE"
"${COMPOSE[@]}" run --rm -T -v "$WORK/data:/data:ro" api python -m backend.vector_store ingest \
    /data/doc.contextual.json --chunked /data/doc.chunked.json --json > "$WORK/report.json"
"$PYTHON" - "$WORK/report.json" >> "$ENV_FILE" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
print(f"AFT_CHUNK_SET_ID={report['chunk_set_id']}")
print(f"AFT_EMBEDDING_FINGERPRINT={report['space_fingerprint']}")
PY
# The pinned model must produce the documented embedding space.
fingerprint=$(sed -n 's/^AFT_EMBEDDING_FINGERPRINT=//p' "$ENV_FILE")
grep -q "GOLDEN_SPACE = \"$fingerprint\"" backend/tests/test_vector_ingestion_real_model.py
echo "ok  the image reproduces the recorded embedding fingerprint"

COMPOSE+=(-f compose.mock.yaml)
"${COMPOSE[@]}" --profile app up -d --wait
port=$(sed -n 's/^AFT_WEB_PORT=//p' "$ENV_FILE")
"$PYTHON" ci/smoke_test.py "$port" | tee "$WORK/smoke.log"

# A refused request must not reach the API at all.
accepted=$(sed -n 's/^questions accepted: //p' "$WORK/smoke.log")
logged=$("${COMPOSE[@]}" logs --no-color --no-log-prefix api | grep -c '"route": *"/api/v1/ask"')
[[ $accepted == "$logged" ]] || { echo "The API handled $logged questions, expected $accepted" >&2; exit 1; }
echo "ok  refused requests never reached the API ($logged questions logged)"

if "${COMPOSE[@]}" exec -T web wget -q -T 3 -O /dev/null http://db:5432 2> "$WORK/web-db.log"; then
    echo "web reached the database" >&2; exit 1
fi
grep -q 'bad address' "$WORK/web-db.log"
echo "ok  web cannot find the database"

for service in api web; do
    container=$("${COMPOSE[@]}" ps -q "$service")
    docker inspect --format '{{.State.Health.Status}} {{.HostConfig.ReadonlyRootfs}} {{.HostConfig.CapDrop}} {{json .HostConfig.PortBindings}}' "$container" > "$WORK/inspect"
    grep -q '^healthy true \[ALL\]' "$WORK/inspect"
    [[ $service != api ]] || grep -q ' {}$' "$WORK/inspect"
done
echo "ok  both healthy, read-only, without capabilities; the API has no published port"

# Nginx must report a stopped API as unreachable, not as a slow answer.
"${COMPOSE[@]}" stop --timeout 5 api 2> /dev/null
"$PYTHON" ci/smoke_test.py "$port" --api-stopped
