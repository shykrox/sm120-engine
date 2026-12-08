#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
if [[ $# != 2 ]]; then echo "usage: $0 PACK OUTPUT_DIR" >&2; exit 2; fi
pack="$(realpath "$1")"; mkdir -p "$2"; out="$(realpath "$2")"; cd "$repo"
flags="$(sed -n "s/^flags='\(.*\)'/\1/p" benchmarks/fixes/f023d6_run.sh) -DSM120_F024_TP2_OUTPUT -DSM120_F024A2_ROWS -DSM120_F024A2_TRACE"
bash engine/tools/build.sh -j3 BUILD=build/f024a2-trace "QWEN4_PROFILE_FLAGS=$flags" build/f024a2-trace/test-f024a2-graph build/f024a2-trace/test-f024a2-rows
[[ -f engine/build/f013-check/gated-position9.txt ]] || { echo 'Missing archived F013 real activation fixture' >&2; exit 1; }
cp engine/build/f013-check/gated-position9.txt engine/build/f024a2-trace/gated-position9.txt
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024a2-trace/test-f024a2-rows "$pack" "$out/memcheck.json" --test-arg /binary/gated-position9.txt --memcheck --timeout 1200
for prefix in 0 4096 8192; do
 python3 -B benchmarks/fixes/f009_validation.py engine/build/f024a2-trace/test-f024a2-graph "$pack" "$out/prefix-$prefix.json" --test-arg "$prefix" --timeout 1200
done
inject_flags="$flags -DSM120_F024A2_INJECT"
bash engine/tools/build.sh -j3 BUILD=build/f024a2-inject "QWEN4_PROFILE_FLAGS=$inject_flags" build/f024a2-inject/test-f024a2-rows
cp engine/build/f013-check/gated-position9.txt engine/build/f024a2-inject/gated-position9.txt
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024a2-inject/test-f024a2-rows "$pack" "$out/inject.json" --test-arg /binary/gated-position9.txt --test-arg inject --timeout 1200
bash engine/tools/build.sh -j3 BUILD=build/f024a2-bench "QWEN4_PROFILE_FLAGS=$flags" build/f024a2-bench/test-f024a2-bench
cp engine/build/f013-check/gated-position9.txt engine/build/f024a2-bench/gated-position9.txt
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024a2-bench/test-f024a2-bench "$pack" "$out/bench.json" --test-arg /binary/gated-position9.txt --timeout 1200
