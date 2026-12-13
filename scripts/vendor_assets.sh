#!/usr/bin/env bash
# Vendor Chart.js into the package so the dashboard works without internet access.
# Uses the npm registry (no CDN needed). Run once after cloning.
set -euo pipefail
VERSION="4.4.1"
DEST="$(cd "$(dirname "$0")/.." && pwd)/src/thetalab/static/chart.umd.min.js"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
(cd "$TMP" && npm pack "chart.js@${VERSION}" --silent >/dev/null && tar xzf "chart.js-${VERSION}.tgz")
cp "$TMP/package/dist/chart.umd.js" "$DEST"
echo "vendored Chart.js ${VERSION} -> ${DEST}"
