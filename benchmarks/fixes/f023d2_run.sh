#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ $# != 2 ]]; then echo "usage: $0 PACK OUTPUT_DIR" >&2; exit 2; fi
pack="$(realpath "$1")"
out="$2"
mkdir -p "$out"
cd "$repo"
bash engine/tools/build.sh -j3 BUILD=build/f023d2 build/f023d2/test-qwen4-f023d2-ple build/f023d2/test-qwen4-f023d2-gdn-prepare build/f023d2/test-qwen4-f023d2-gdn-real
podman run --rm --name "f023d2-ple-$BASHPID" --network=none --pull=never --read-only --cap-drop=ALL -e OMP_NUM_THREADS=4 -v "$repo/engine/build/f023d2:/binary:ro,z" -v "$(dirname "$pack"):/model:ro,z" --entrypoint /binary/test-qwen4-f023d2-ple 711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60 "/model/$(basename "$pack")"
python3 -B benchmarks/fixes/f023d_gdn_run.py --memcheck engine/build/f023d2/test-qwen4-f023d2-gdn-prepare "$out/gdn-memcheck.json"
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f023d2/test-qwen4-f023d2-gdn-real "$pack" "$out/gdn-real.json" --timeout 1200
