#!/usr/bin/env bash
# What must not be in the images, and how they must run (AFT-026).
# Usage: ci/check-images.sh API_IMAGE WEB_IMAGE
#
# Every check must succeed to pass: a command that fails is a problem too.
set -Eeuo pipefail
trap 'echo "Failed: ci/check-images.sh line $LINENO" >&2' ERR
api=$1 web=$2

# The image's own user, as in production.
for image in "$api" "$web"; do
    user=$(docker run --rm --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges --entrypoint id "$image" -u)
    if [[ ! $user =~ ^[1-9][0-9]*$ ]]; then
        echo "$image: runs as root" >&2
        exit 1
    fi
done

# The rest runs as root, because only root can read folders such as /root. It is
# read-only, without a network or mounts, and DAC_READ_SEARCH (read every file) is
# its only capability.
as_root=(docker run --rm --interactive --user 0 --network none --read-only
    --cap-drop ALL --cap-add DAC_READ_SEARCH --security-opt no-new-privileges)

"${as_root[@]}" --entrypoint /app/.venv/bin/python "$api" -I - <<'PY'
import importlib.metadata
import importlib.util
import os
import subprocess
import sys

problems = []
installed = {d.metadata["Name"].lower() for d in importlib.metadata.distributions()}
for name in ("pymupdf", "pymupdf4llm", "pymupdf-layout", "pytest", "jupyter", "pip"):
    if name in installed:
        problems.append(f"package {name} is installed")
for module in ("pymupdf", "fitz", "pymupdf4llm", "backend.evaluation"):
    if importlib.util.find_spec(module.split(".")[0]) and importlib.util.find_spec(module):
        problems.append(f"module {module} can be imported")

# pip could install packages at run time, and its bundled copy is an old version.
for python in ("/usr/local/bin/python", "/app/.venv/bin/python"):
    for module in ("pip", "ensurepip"):
        code = f"import importlib.util as u, sys; sys.exit(u.find_spec('{module}') is not None)"
        if subprocess.run([python, "-I", "-c", code]).returncode != 0:
            problems.append(f"{python} has {module}")


def unreadable(error):
    raise error


forbidden = ("holdout", "golden", "calibration", ".env", "credentials")
searched = 0
for folder, folders, files in os.walk("/", onerror=unreadable):
    if folder == "/":
        folders[:] = [f for f in folders if f not in ("proc", "sys", "dev")]
    searched += 1
    # Other projects' packages have harmless files with such names.
    foreign = "/site-packages/" in folder + "/" and "/site-packages/backend" not in folder
    for file in files:
        name = file.lower()
        path = os.path.join(folder, file)
        if name.startswith("pip-") and name.endswith(".whl"):
            problems.append(f"file {path}")
        elif not foreign and any(word in name for word in forbidden):
            problems.append(f"file {path}")
if os.listdir("/models"):
    problems.append("/models is not empty")
for name in os.environ.keys() - {"GPG_KEY"}:  # Python's public release key
    if any(word in name for word in ("KEY", "PASSWORD", "TOKEN", "SECRET")):
        problems.append(f"environment variable {name}")
if problems:
    sys.exit("API image:\n  " + "\n  ".join(problems))
print(f"API image: {len(installed)} packages, {searched} folders, no forbidden content")
PY

"${as_root[@]}" --entrypoint sh "$web" -eu <<'SH'
found=$(find / \( -path /proc -o -path /sys -o -path /dev \) -prune -o -type f \
    \( -name "*.map" -o -name ".env*" -o -name "*credentials*" -o -name "*holdout*" \
    -o -name "*.ts" -o -name "*.tsx" \) -print)
if [ -n "$found" ]; then echo "web image: $found" >&2; exit 1; fi
found=$(find / \( -path /proc -o -path /sys -o -path /dev \) -prune -o -type d -name node_modules -print)
if [ -n "$found" ]; then echo "web image: $found" >&2; exit 1; fi
if [ ! -s /usr/share/nginx/html/THIRD-PARTY-LICENSES.txt ]; then
    echo "web image: no license notices" >&2; exit 1
fi
# grep: 0 is a match, 1 is none, anything else is an error.
status=0
grep -rlE "sk-ant-|ANTHROPIC_API_KEY|PGPASSWORD" /usr/share/nginx/html || status=$?
if [ "$status" != 1 ]; then echo "web image: credential names in the page" >&2; exit 1; fi
echo "web image: no forbidden content"
SH

# Values of variables and build arguments stay in an image's history. It is read
# completely before the search, and it is never printed.
credential="sk-ant-|(api_key|password|secret|token)[\"']?[=:]"
for image in "$api" "$web"; do
    if ! history=$(docker history --no-trunc --format '{{.CreatedBy}}' "$image" 2> /dev/null) \
        || [[ -z $history ]]; then
        echo "$image: the history cannot be read" >&2
        exit 1
    fi
    shopt -s nocasematch
    if [[ $history =~ $credential ]]; then
        echo "$image: possible credential in the history" >&2
        exit 1
    fi
    shopt -u nocasematch
    echo "$image: no credential in the history"
done
