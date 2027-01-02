#!/usr/bin/env bash
# What must not be in the images, and how they must run (AFT-026).
# Usage: ci/check-images.sh API_IMAGE WEB_IMAGE
set -Eeuo pipefail
api=$1 web=$2

docker run --rm -i --network none --read-only --entrypoint python "$api" - <<'PY'
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path

problems = []
installed = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
for name in ("pymupdf", "pymupdf4llm", "pymupdf-layout", "pytest", "jupyter", "pip"):
    if name in installed:
        problems.append(f"package {name} is installed")
for module in ("pymupdf", "fitz", "pymupdf4llm", "backend.evaluation"):
    if importlib.util.find_spec(module.split(".")[0]) and importlib.util.find_spec(module):
        problems.append(f"module {module} can be imported")

forbidden = ("holdout", "golden", "calibration", ".env", "credentials")
for root in ("/app", "/models", "/home", "/root", "/tmp", "/build"):
    for path in Path(root).rglob("*"):
        name = path.name.lower()
        if "site-packages" in path.parts and "backend" not in path.parts:
            continue  # other projects' files
        if path.is_file() and any(word in name for word in forbidden):
            problems.append(f"file {path}")
if list(Path("/models").iterdir()):
    problems.append("/models is not empty")
for name in os.environ.keys() - {"GPG_KEY"}:  # Python's public release key
    if any(word in name for word in ("KEY", "PASSWORD", "TOKEN", "SECRET")):
        problems.append(f"environment variable {name}")
if os.getuid() == 0:
    problems.append("runs as root")
if problems:
    sys.exit("API image:\n  " + "\n  ".join(problems))
print(f"API image: {len(installed)} packages, no forbidden content")
PY

docker run --rm --network none --read-only --entrypoint sh "$web" -c '
    test "$(id -u)" != 0 || { echo "web image: runs as root"; exit 1; }
    found=$(find /usr/share/nginx /etc/nginx /home /root /tmp /build 2>/dev/null \
        \( -name "*.map" -o -name ".env*" -o -name node_modules -o -name "*.ts" -o -name "*.tsx" \))
    test -z "$found" || { echo "web image: $found"; exit 1; }
    test -s /usr/share/nginx/html/THIRD-PARTY-LICENSES.txt || { echo "web image: no license notices"; exit 1; }
    if grep -rlE "sk-ant-|ANTHROPIC_API_KEY|PGPASSWORD" /usr/share/nginx/html; then
        echo "web image: credential names in the page"; exit 1
    fi
    echo "web image: no forbidden content"'

# Values of environment variables and build arguments stay in an image's history.
for image in "$api" "$web"; do
    if docker history --no-trunc --format '{{.CreatedBy}}' "$image" \
        | grep -qiE 'sk-ant-|(api_key|password|secret|token)='; then
        echo "$image: possible credential in the history" >&2
        exit 1
    fi
done
