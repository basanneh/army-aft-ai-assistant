#!/usr/bin/env bash
# Migrations, vector storage, retrieval, RAG and the API against a temporary
# PostgreSQL with pgvector (AFT-026). Fake embeddings and MockProvider: no model
# download, no paid call.
source "$(dirname "$0")/temporary-stack.sh"

"${COMPOSE[@]}" up -d --wait db

set -a
# shellcheck source=/dev/null
source <(grep '^PG' "$ENV_FILE")
set +a

cd backend
echo "Migrating twice: the second run must find nothing to do."
"$PYTHON" -m backend.vector_store migrate
"$PYTHON" -m backend.vector_store migrate 2>&1 | tee "$WORK/migrate.log"
grep -q 'applied now: none' "$WORK/migrate.log"

AFT_DB_TESTS=1 "$PYTHON" -m pytest -p no:cacheprovider --junitxml="$WORK/result.xml" \
    tests/test_database_integration.py \
    tests/test_vector_store_integration.py \
    tests/test_semantic_retrieval_integration.py \
    tests/test_hybrid_retrieval_integration.py \
    tests/test_bm25_integration.py \
    tests/test_api_integration.py

# These tests skip themselves without a database. Here that would hide a mistake.
"$PYTHON" - "$WORK/result.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

suite = ET.parse(sys.argv[1]).getroot().find("testsuite")
if int(suite.get("tests")) == 0 or int(suite.get("skipped")) != 0:
    sys.exit(f"{suite.get('skipped')} of {suite.get('tests')} integration tests were skipped")
PY
