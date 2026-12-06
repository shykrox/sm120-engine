#!/usr/bin/env bash
# Reuse the pinned checkpoints and compare at the same forced positions.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
output="${1:?provide an output directory}"
mkdir "$output"
fixtures=reports/mission-08/forced-cases.json
for name in p42 arithmetic-fr code-en; do
    ids="$(jq -er --arg name "$name" '.[] | select(.name==$name) | .ids | join(",")' "$fixtures")"
    prefill="$(jq -er --arg name "$name" '.[] | select(.name==$name) | .prefill' "$fixtures")"
    python3 -B engine/tools/run_cuda.py --modelopt Qwen3-8B-modelopt-p42 \
        --ids "$ids" --generate 0 --logits --forced-prefill "$prefill" \
        --manifest "$output/$name.native.manifest.json" \
        > "$output/$name.native.json" 2> "$output/$name.native.stderr"
done
