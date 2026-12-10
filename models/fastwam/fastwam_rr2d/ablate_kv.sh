#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RR_OUTPUT:?Set RR_OUTPUT to a fresh directory for a matched four-arm comparison}"
for kv in off lifetime; do
    RR_MODES="baseline adaptive_2d" RR_KV="$kv" bash fastwam_rr2d/evaluate.sh
done
python -m fastwam_rr2d.report "$RR_OUTPUT" --out "$RR_OUTPUT/report"
