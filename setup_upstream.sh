#!/usr/bin/env bash
# CatGEdit builds on CatFlow (https://github.com/minkyu1022/CatFlow, commit a40d57e).
# This script fetches the upstream files listed in patches/upstream_files.txt, copies them
# into this tree and applies patches/catflow_upstream.patch (our modifications).
# Run once from anywhere:  bash setup_upstream.sh
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=a40d57e840c5c76970a21a7719c6998c9d7dbef3
SRC=${CATFLOW_UPSTREAM:-.upstream/CatFlow}

[ -d "$SRC/.git" ] || git clone https://github.com/minkyu1022/CatFlow.git "$SRC"
git -C "$SRC" fetch -q origin "$COMMIT" 2>/dev/null || true
git -C "$SRC" checkout -q "$COMMIT"

while read -r f; do
    [ -n "$f" ] || continue
    mkdir -p "$(dirname "$f")"
    cp "$SRC/$f" "$f"
done < patches/upstream_files.txt

patch -p1 --forward --silent < patches/catflow_upstream.patch
echo "Upstream CatFlow files restored and patched ($(wc -l < patches/upstream_files.txt) files)."
