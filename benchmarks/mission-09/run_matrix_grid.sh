#!/usr/bin/env bash
# Paired M1/matrix test with the same Qwen3 IDs and frozen ModelOpt weights.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
output="${1:?provide an output directory}"
mkdir "$output"
ids="$(python3 -c 'print(",".join(["155","284","220","17"]*128))')"
for trial in 1 2; do
    for chunk in 0 16 64 256; do
        options=()
        if [[ "$chunk" != 0 ]]; then
            options=(--prefill-chunk "$chunk" --prefill-partitioned)
        fi
        tag="$chunk-$trial"
        python3 -B engine/tools/run_cuda.py --tp2-modelopt Qwen3-8B-modelopt-p42 \
            --ids "$ids" --generate 32 --decode-partitioned --timings "${options[@]}" \
            --manifest "$output/$tag.manifest.json" > "$output/$tag.json"
    done
done
python3 -B benchmarks/mission-09/summarize_matrix.py "$output"
