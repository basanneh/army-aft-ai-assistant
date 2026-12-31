#!/usr/bin/env bash
# Runs the browser suite in WebKit, inside Playwright's own Docker image, which
# has the system libraries that WebKit needs. Extra arguments go to Playwright.
#
# The container has no network, so nothing in it can reach a backend, the
# database or the paid API.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION=1.66.1
IMAGE="mcr.microsoft.com/playwright:v${VERSION}-noble@sha256:6e51ecafc37cbc4a35e851b5610767561f89e7f0de7d2e91032b74a24f854199"

installed=$(node -p 'require("@playwright/test/package.json").version')
if [[ $installed != "$VERSION" ]]; then
  echo "Playwright $installed is installed, but this script uses the image for" \
    "$VERSION. Update VERSION and the digest in e2e/run-webkit.sh." >&2
  exit 1
fi

name="aft-e2e-webkit-$$"
# --rm removes the container when it ends. This also covers an interruption.
cleanup() { docker rm --force "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Docker would create a missing dist/ for the mount below as root, and later
# builds could not write to it.
mkdir -p dist

# In the background, because bash runs traps only between commands.
# dist/ is private to the container, so that a build here stays unchanged.
docker run --rm --init --name "$name" \
  --network none --ipc host \
  --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --env PLAYWRIGHT_HTML_OUTPUT_DIR=playwright-report/webkit \
  --volume "$PWD:/frontend" --workdir /frontend \
  --tmpfs "/frontend/dist:uid=$(id -u),gid=$(id -g)" \
  "$IMAGE" \
  npx playwright test --project=webkit --project=touch-webkit \
  --output=test-results/webkit "$@" &
wait $!
