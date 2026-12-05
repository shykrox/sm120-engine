#!/usr/bin/env bash
set -euo pipefail
engine="$(cd "$(dirname "$0")/.." && pwd)"
ids="${1:-155,284,220,17}"
count="${2:-4}"
OMP_NUM_THREADS=4 nice -n 10 "$engine/build/sm120-run" "$engine/checkpoints/Qwen3-8B" \
    --ids "$ids" --generate "$count" --logits > "$engine/build/native.json"
podman run --rm --name "m03-oracle-$$" --network=none --pull=never --read-only --memory=44g \
    --env HF_HUB_OFFLINE=1 -v "$engine:/src:ro,z" --entrypoint /opt/sglang/bin/python \
    8aeb1595ac55 -B /src/validation/oracle.py /src/checkpoints/Qwen3-8B "$ids" "$count" > "$engine/build/oracle.json"
python3 "$engine/validation/compare.py" "$engine/build/native.json" "$engine/build/oracle.json"
