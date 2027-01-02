#!/usr/bin/env bash
# Vulnerabilities, secrets and Dockerfile mistakes (AFT-026). The policy is in
# ci/scan_report.py, the exceptions are in ci/trivyignore.yaml.
# Usage: ci/scan.sh repository | ci/scan.sh image IMAGE
# The full result is written to scan-reports/.
set -Eeuo pipefail
cd "$(dirname "$0")/.."

# The image, not Trivy's GitHub Action: one pinned digest and no nested actions.
TRIVY=ghcr.io/aquasecurity/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p scan-reports "$work/cache"

case ${1:-} in
    repository)
        name=repository
        mkdir "$work/input"
        # Files that Git knows or would add: never .env, and never the holdout.
        git ls-files -z --cached --others --exclude-standard -- \
            ':!backend/src/backend/evaluation/datasets/holdout' \
            | tar --create --null --files-from=- --ignore-failed-read 2> /dev/null \
            | tar --extract --directory "$work/input"
        scan=(filesystem --scanners "vuln,secret,misconfig" --include-dev-deps /work/input)
        ;;
    image)
        name=$(tr -c 'a-zA-Z0-9\n' - <<< "$2")
        docker save "$2" --output "$work/image.tar"
        scan=(image --scanners "vuln,secret" --input /work/image.tar)
        ;;
    *)
        echo "Usage: $0 repository | image IMAGE" >&2
        exit 2
        ;;
esac

# The Docker socket is not shared with the scanner: it would be root access.
docker run --rm --user "$(id -u):$(id -g)" --cap-drop ALL \
    --volume "$work:/work" --volume "$PWD/ci/trivyignore.yaml:/trivyignore.yaml:ro" \
    "$TRIVY" --quiet --cache-dir /work/cache --timeout 10m \
    "${scan[0]}" --ignorefile /trivyignore.yaml --show-suppressed --format json \
    "${scan[@]:1}" > "scan-reports/$name.json"

python3 ci/scan_report.py "scan-reports/$name.json" "$name"
