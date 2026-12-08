#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
if [[ $# != 2 ]]; then echo "usage: $0 PACK OUTPUT_DIR" >&2; exit 2; fi
pack="$(realpath "$1")"
mkdir -p "$2"
out="$(realpath "$2")"
cd "$repo"
fixture=engine/build/f013-check/gated-position9.txt
[[ -f "$fixture" ]] || { echo "Missing archived F013 real activation: $fixture" >&2; exit 1; }
mkdir -p engine/build/f024
cp "$fixture" engine/build/f024/gated-position9.txt
bash engine/tools/build.sh -j3 BUILD=build/f024 build/f024/test-f024-gdn-device-checkpoint build/f024/test-f024-q8-tp2-resident
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024/test-f024-gdn-device-checkpoint "$pack" "$out/gdn.json" --memcheck --timeout 1200
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024/test-f024-q8-tp2-resident "$pack" "$out/q8.json" --test-arg /binary/gated-position9.txt --memcheck --timeout 1200
flags="$(sed -n "s/^flags='\(.*\)'/\1/p" benchmarks/fixes/f023d6_run.sh) -DSM120_F024_TP2_OUTPUT"
bash engine/tools/build.sh -j3 BUILD=build/f024-integrated "QWEN4_PROFILE_FLAGS=$flags" build/f024-integrated/test-f024-qwen4-layer0-output
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024-integrated/test-f024-qwen4-layer0-output "$pack" "$out/layer0.json" --timeout 1200
