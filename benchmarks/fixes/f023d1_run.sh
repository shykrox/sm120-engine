#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ $# != 2 ]]; then
  echo "usage: $0 PACK OUTPUT_DIR" >&2
  exit 2
fi
pack="$1"
out="$2"
mkdir -p "$out"
cd "$repo"
for prefix in 14 2050 4096 8192; do
  for layer in 3 7 11 15 19 23 27 31 35 39; do
    python3 -B benchmarks/mission-13/run_cuda_test.py \
      engine/build/f023d1/test-qwen4-f023d1-real "$pack" "$out/${prefix}-${layer}.json" \
      --test-arg="$prefix" --test-arg="$layer" --timeout=300
  done
done
