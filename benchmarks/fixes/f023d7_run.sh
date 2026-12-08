#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ $# != 2 ]]; then echo "usage: $0 PACK OUTPUT_DIR" >&2; exit 2; fi
pack="$(realpath "$1")"
mkdir -p "$2"
out="$(realpath "$2")"
cd "$repo"
flags=$(sed -n "s/^flags='\(.*\)'/\1/p" benchmarks/fixes/f023d6_run.sh)
bash engine/tools/build.sh -j3 BUILD=build/f023d7 "QWEN4_PROFILE_FLAGS=$flags" build/f023d7/test-qwen4-f023d7-forty build/f023d7/test-qwen4-f023d7-four
for prefix in 1 2050 4096 8192; do
  python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f023d7/test-qwen4-f023d7-forty "$pack" "$out/prefix-$prefix.json" --test-arg="$prefix" --timeout 1200
done
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f023d7/test-qwen4-f023d7-four "$pack" "$out/memcheck.json" --test-arg=1 --memcheck --timeout 1200
