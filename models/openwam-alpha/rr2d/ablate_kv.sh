#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RR_OUTPUT:?Set RR_OUTPUT to a fresh directory for one matched four-arm comparison}"
mkdir -p "$RR_OUTPUT"
runs=()
for kv in off lifetime; do
    for mode in baseline adaptive_2d; do
        dir="$RR_OUTPUT/$mode-kv-$kv"
        runs+=("$dir")
        if [[ -f "$dir/COMPLETE" ]]; then continue; fi
        RR_MODE="$mode" RR_KV="$kv" bash rr2d/evaluate.sh "${RR_HORIZON:-16}" "$dir"
        touch "$dir/COMPLETE"
    done
done
"${SERVER_PYTHON:-/root/openwam-policy-env/bin/python}" -m rr2d.report "$RR_OUTPUT/report" "${runs[@]}"
