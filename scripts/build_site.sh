#!/usr/bin/env bash
# Build the demo page into a folder (default: _site) that any static host can serve.
# The page reads every number from results/findings.json, so this only copies files.
set -euo pipefail

out="${1:-_site}"
cd "$(dirname "$0")/.."

rm -rf "$out"
mkdir -p "$out"
cp site/index.html site/styles.css site/favicon.svg "$out/"
cp site/*.js "$out/"
cp results/findings.json "$out/findings.json"
touch "$out/.nojekyll"
echo "Built the demo in $out"
