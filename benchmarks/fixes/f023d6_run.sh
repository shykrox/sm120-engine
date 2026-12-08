#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ $# != 2 ]]; then echo "usage: $0 PACK OUTPUT_DIR" >&2; exit 2; fi
pack="$(realpath "$1")"
mkdir -p "$2"
out="$(realpath "$2")"
cd "$repo"
flags='-DSM120_F023D5_TREE -DSM120_F011_RESIDUAL_TRACE -DSM120_F008_ROUTER -DSM120_F008_HC_NORMALIZE -DSM120_F008_Q8_KERNEL -DSM120_F008_W4A16 -DSM120_F009_HC_INJECT -DSM120_F009_HC_NORMALIZE -DSM120_F009_MOE_OVERLAP -DSM120_F011_Q8_GROUP -DSM120_F014_FUSED_CHECK -DSM120_F016_GROUPED -DSM120_F017_DEVICE_GDN -DSM120_F019B_RESIDENT_MOE -DSM120_F019C_ALL_RESIDENT_MOE -DSM120_F019C_DEVICE_CHAIN -DSM120_F019_CACHE_TRACE'
bash engine/tools/build.sh -j3 BUILD=build/f023d6 "QWEN4_PROFILE_FLAGS=$flags" build/f023d6/test-qwen4-f023d6-three build/f023d6/test-qwen4-f023d5-layer0
for prefix in 1 4096 8192; do
  python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f023d6/test-qwen4-f023d6-three "$pack" "$out/prefix-$prefix.json" --test-arg="$prefix" --timeout 1200
done
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f023d6/test-qwen4-f023d5-layer0 "$pack" "$out/layer0.json" --timeout 1200
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f023d6/test-qwen4-f023d6-three "$pack" "$out/memcheck.json" --memcheck --timeout 1200
