#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
if [[ $# != 2 ]]; then echo "usage: $0 PACK OUTPUT_DIR" >&2; exit 2; fi
pack="$(realpath "$1")"; mkdir -p "$2"; out="$(realpath "$2")"; cd "$repo"
flags="$(sed -n "s/^flags='\(.*\)'/\1/p" benchmarks/fixes/f023d6_run.sh) -DSM120_F024_TP2_OUTPUT -DSM120_F024A_ROUTE_TRACE"
bash engine/tools/build.sh -j3 BUILD=build/f024a "QWEN4_PROFILE_FLAGS=$flags" build/f024a/test-f024a-trace
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024a/test-f024a-trace "$pack" "$out/manifest.json" --timeout 1200 > "$out/trace.txt" 2>&1
python3 -B benchmarks/fixes/f024a/summarize.py "$out/trace.txt" "$out/summary.json"
bash engine/tools/build.sh -j3 BUILD=build/f024 build/f024/test-f024-q8-tp2-resident
[[ -f engine/build/f024/gated-position9.txt ]] || { echo 'Missing archived F013 activation fixture in engine/build/f024' >&2; exit 1; }
python3 -B benchmarks/fixes/f009_validation.py engine/build/f024/test-f024-q8-tp2-resident "$pack" "$out/shards.json" --test-arg /binary/gated-position9.txt --memcheck --timeout 1200
