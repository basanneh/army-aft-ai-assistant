#!/usr/bin/env bash
# Vulnerabilities, secrets and Dockerfile mistakes (AFT-026). The policy is in
# ci/scan_report.py, the exceptions are in ci/trivyignore.yaml.
# Usage: ci/scan.sh repository | ci/scan.sh image IMAGE | ci/scan.sh directory PATH
#
# Trivy's own report can contain the text around a secret, and an image's history
# and environment. It stays in a temporary folder that is always deleted. Only the
# sanitized report is written to scan-reports/, which CI publishes.
set -Eeuo pipefail
cd "$(dirname "$0")/.."

# The image, not Trivy's GitHub Action: one pinned digest and no nested actions.
TRIVY=ghcr.io/aquasecurity/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36

reports=${AFT_CI_REPORTS:-scan-reports}
umask 077
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/cache" "$work/input"

kind=${1:-}
case $kind in
    repository)
        name=repository
        # Files that Git knows or would add: never .env, and never the holdout.
        # Files that are deleted but still in the index do not exist here.
        git ls-files -z --cached --others --exclude-standard -- \
            ':!backend/src/backend/evaluation/datasets/holdout' \
            | while IFS= read -r -d '' file; do [[ ! -e $file ]] || printf '%s\0' "$file"; done \
            | tar --create --null --files-from=- \
            | tar --extract --directory "$work/input"
        scan=(filesystem --scanners "vuln,secret,misconfig" --include-dev-deps /work/input)
        ;;
    directory)
        name=directory
        cp -R "$2/." "$work/input"
        scan=(filesystem --scanners secret /work/input)
        ;;
    image)
        name=$(tr -c 'a-zA-Z0-9\n' - <<< "$2")
        docker save "$2" --output "$work/image.tar"
        scan=(image --scanners "vuln,secret" --input /work/image.tar)
        ;;
    *)
        echo "Usage: $0 repository | image IMAGE | directory PATH" >&2
        exit 2
        ;;
esac

# An older report must not look like the result of this scan.
mkdir -p "$reports"
rm -f "$reports/$name.json"

# Trivy would silently use its defaults if the configuration did not exist.
for file in ci/trivy-secret.yaml ci/trivyignore.yaml; do
    [[ -s $file ]] || { echo "$file is missing" >&2; exit 1; }
    cp "$file" "$work/"
done

# The Docker socket is not shared with the scanner: it would be root access.
# Trivy's messages can name a file, never its content; they are shown on an error.
if ! docker run --rm --user "$(id -u):$(id -g)" --cap-drop ALL \
    --volume "$work:/work" \
    "$TRIVY" --quiet --cache-dir /work/cache --timeout 10m \
    "${scan[0]}" --secret-config /work/trivy-secret.yaml \
    --ignorefile /work/trivyignore.yaml --show-suppressed \
    --format json --output /work/raw.json "${scan[@]:1}"; then
    echo "Trivy failed: no report was made" >&2
    exit 1
fi

python3 ci/scan_report.py "$work/raw.json" "$reports/$name.json" "$name"
