#!/usr/bin/env bash
set -euo pipefail
engine="$(cd "$(dirname "$0")/.." && pwd)"
bash "$engine/tools/build.sh" test
exec podman run --rm --name "m03-tests-$$" --network=none --pull=never --read-only \
    --tmpfs /tmp:rw,exec,size=32m \
    -v "$engine:/workspace/engine:ro,z" \
    -v "$engine/../design/mission-02:/workspace/design/mission-02:ro,z" \
    -w /workspace --env QWEN3_MODEL_DIR=/workspace/engine/checkpoints/Qwen3-8B \
    --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 --entrypoint /opt/sglang/bin/python \
    8aeb1595ac55 -B -m unittest engine.tests.compiler_test engine.tests.test_text
