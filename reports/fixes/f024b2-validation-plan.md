# F024B2 Validation and Benchmark Plan

Reproducible, GPU-guarded command plan for validating the uncommitted F024B2 changes (low-overhead layer-0 resident GDN TP2 owner) against the historical F023D9D-derived GPU0 path.

## 1. Inspected Uncommitted Changes

Working tree at `95eda223a05a0eaf0af31a1e6aff1c821db1186c` has 3 modified tracked files and 1 new untracked file:
- `engine/Makefile`: replaces `qwen4-gdn-input-tp2.o` / `qwen4-q8-rows-tp2.o` linkage in `test-f024b-gdn-layer`, `test-f024b-graph`, and `SM120_F024B_GDN_TP2` `sm120-qwen4-cuda` with `$(BUILD)/qwen4-gdn-layer-tp2.o`.
- `engine/backends/qwen4_gdn_layer_tp2.hpp`: replaces inline composite owner with pimpl `Storage`, `RankRecurrenceHandle` / `RankPrepareHandle`, and device/host checkpoint & restore methods.
- `engine/backends/qwen4_gdn_layer_tp2.cu` (new, 1157 lines): single-stream-per-rank implementation, push-based `cudaMemcpyPeerAsync` P2P transfers, BF16 gated-half transport, coalesced tiled recurrence, `recover(...)`, `SM120_F024A2_INJECT` P2P failure injection (`cudaMemcpyPeerAsync(nullptr, ...)`), and the independent opt-in `SM120_F024B2_GRAPH=1` env var (sublayer-body CUDA graph capture/launch inside `Qwen4CudaGdnLayerTp2`, **untested and experimental**, distinct from the graph-level `SM120_F015_LAYER_GRAPH` / `use_cuda_layer0_graph()` option).
- `engine/runtime/qwen4_graph.hpp`: updates `Checkpoint::DeviceState` (`tp2_layer` owner pointer) and `checkpoint()` / `restore()` to use the new `Qwen4CudaGdnLayerTp2` checkpoint/restore APIs.

## 2. Prerequisites and Environment Check

- **Present in workspace**:
  - Real activation fixture: `engine/build/f013-check/activation-position9.txt` (25,998 B).
  - Shared GPU guard lock directory: `experiments/mission-02` (used via `fcntl.flock` in `benchmarks/mission-06/run_sglang.py:run_guarded`).
  - Existing validation/benchmark harnesses: `benchmarks/fixes/f009_validation.py`, `benchmarks/fixes/f024b_run.py`, `benchmarks/fixes/f024b_summarize.py`, `benchmarks/fixes/f023d6_run.sh`.
- **Host environment (corrected)**:
  - Prior draft errors claiming `/srv/ai/models/...ninfer`, `podman` storage, CUDA image `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`, dual RTX 5080 P2P, and `comfyui` were missing/inaccessible were **sandbox visibility errors**, false for the host. All are present on the target dual-GPU host and used by `f009_validation.py` and `f024b_run.py`.

## 3. Guarded Validation & Benchmark Command Plan

Run all commands from `/srv/ai/research/sm120-engine` on the target dual-GPU host. Every GPU command below uses `f009_validation.py` or `f024b_run.py`, which serialize through `run_guarded` (`experiments/mission-02` `flock`, `comfyui` safety checks, `--network=none --read-only --cap-drop=ALL`). Run serially; use fresh output paths.

### 3.1 Environment Variables

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
out=engine/build/f024b2-evidence
mkdir -p "$out"

base_flags="$(sed -n "s/^flags='\(.*\)'/\1/p" benchmarks/fixes/f023d6_run.sh)"
release_flags="$base_flags -DSM120_F024_TP2_OUTPUT -DSM120_F024A2_ROWS -DSM120_F024B_GDN_TP2"
inject_flags="$release_flags -DSM120_F024A2_TRACE -DSM120_F024A2_INJECT"
```

### 3.2 Exact Builds

```bash
# 1. Instrumented test binaries (bitwise + trace + P2P failure injection)
bash engine/tools/build.sh -j3 BUILD=build/f024b2-inject "QWEN4_PROFILE_FLAGS=$inject_flags" \
  build/f024b2-inject/test-f024b-gdn-layer build/f024b2-inject/test-f024b-graph
cp engine/build/f013-check/activation-position9.txt engine/build/f024b2-inject/activation-position9.txt

# 2. Uninstrumented greedy CLI binary (used for both historical and --tp2 runs)
bash engine/tools/build.sh -j3 BUILD=build/f024b2-release "QWEN4_PROFILE_FLAGS=$release_flags" qwen4-cuda

# 3. Default unflagged fallback build check
bash engine/tools/build.sh -j3 BUILD=build/f024b2-fallback qwen4-cuda
```

### 3.3 Compute Sanitizer (Memcheck)

```bash
python3 -B benchmarks/fixes/f009_validation.py \
  engine/build/f024b2-inject/test-f024b-gdn-layer "$pack" "$out/memcheck.json" \
  --test-arg /binary/activation-position9.txt --memcheck --timeout 1200
```

### 3.4 Standalone Bitwise GDN Layer + Sublayer Microbenchmark

```bash
# Bitwise parity (4 steps: output, left/right recurrent state, left/right conv history) + 3 alternating 32-iter pairs
python3 -B benchmarks/fixes/f009_validation.py \
  engine/build/f024b2-inject/test-f024b-gdn-layer "$pack" "$out/gdn-layer.json" \
  --test-arg /binary/activation-position9.txt --test-arg bench --timeout 1200
```

### 3.5 Full-Graph Bitwise, Rollback, and P2P Fault-Injection Tests

Tests 40-layer residuals/attention/routes, all 248,320 logits at 4 forced positions (`{2229, 5631, 1725, 13}`), GDN/convolution states, QSA caches, checkpoint rollback/replay, and synchronous P2P error injection + recovery at prefixes 0, 4096, and 8192:

```bash
for prefix in 0 4096 8192; do
  python3 -B benchmarks/fixes/f009_validation.py \
    engine/build/f024b2-inject/test-f024b-graph "$pack" "$out/graph-prefix-${prefix}.json" \
    --test-arg "$prefix" --timeout 1200
done
```

### 3.6 Three Matched Alternating Greedy Pairs per Context (Short / 4K / 8K) + Nsight

Uses the same uninstrumented `engine/build/f024b2-release/sm120-qwen4-cuda` binary without (`base`, historical) and with (`--tp2`, setting `SM120_F024B_GDN_TP2=1`; leave `SM120_F024B2_GRAPH` unset, as that independent opt-in sublayer graph mode is untested and experimental, distinct from `SM120_F015_LAYER_GRAPH`). Run **3 paired alternating loops (`ABBAAB`: base/tp2, tp2/base, base/tp2)** at each context (`10`, `4096`, `8192`), not a single pair:

```bash
run_one() {
  local ctx="$1" tag="$2" idx="$3" mode="$4"
  local tp2_flag=()
  [[ "$mode" == "tp2" ]] && tp2_flag=(--tp2)
  python3 -B benchmarks/fixes/f024b_run.py \
    engine/build/f024b2-release/sm120-qwen4-cuda "$pack" "$out/bench-${tag}-${idx}-${mode}.manifest.json" \
    --context "$ctx" --tokens 32 "${tp2_flag[@]}" --timeout 1200 > "$out/bench-${tag}-${idx}-${mode}.json"
}

for spec in "10:10" "4096:r1-4096" "8192:r1-8192"; do
  ctx="${spec%%:*}"; tag="${spec##*:}"
  run_one "$ctx" "$tag" 1 base; run_one "$ctx" "$tag" 1 tp2
  run_one "$ctx" "$tag" 2 tp2;  run_one "$ctx" "$tag" 2 base
  run_one "$ctx" "$tag" 3 base; run_one "$ctx" "$tag" 3 tp2
done

python3 -B benchmarks/fixes/f024b_summarize.py \
  "$out"/bench-10-{1,2,3}-{base,tp2}.json \
  "$out"/bench-r1-4096-{1,2,3}-{base,tp2}.json \
  "$out"/bench-r1-8192-{1,2,3}-{base,tp2}.json \
  > "$out/benchmark-summary.json"

# Instrumented full-graph Nsight Systems traces (10 prompt IDs, 4 emissions)
python3 -B benchmarks/fixes/f024b_run.py \
  engine/build/f024b2-release/sm120-qwen4-cuda "$pack" "$out/nsys-base-manifest.json" \
  --context 10 --tokens 4 --profile-output "$out/nsys-base" --timeout 1200 > "$out/nsys-base.json"
python3 -B benchmarks/fixes/f024b_run.py \
  engine/build/f024b2-release/sm120-qwen4-cuda "$pack" "$out/nsys-tp2-manifest.json" \
  --context 10 --tokens 4 --tp2 --profile-output "$out/nsys-tp2" --timeout 1200 > "$out/nsys-tp2.json"
python3 -B benchmarks/fixes/f024b_full_profile_summary.py "$out/nsys-base/trace.sqlite" "$out/nsys-base-summary.json"
python3 -B benchmarks/fixes/f024b_full_profile_summary.py "$out/nsys-tp2/trace.sqlite" "$out/nsys-tp2-summary.json"
```

### 3.7 Pass Criteria & Evidence Layout

- All builds exit 0; `memcheck.json` reports `returncode: 0` (0 sanitizer errors).
- `gdn-layer.json` and `graph-prefix-{0,4096,8192}.json` are GPU guard manifests (`f009_validation.py`): they record `returncode: 0` and `container_removed: true`, **not** embedded stdout, so guard manifests alone do not prove stdout outcomes. Capture and verify stdout separately to confirm `logits_changed=0`, `top1_changed=0`, `rollback=exact bitwise=PASS`, and `F024B injected P2P failure and graph checkpoint recovery PASS`.
- In `benchmark-summary.json`, all 3 paired runs at each context (`10`, `4096`, `8192`) have identical 32 `generated_ids` and identical `last_logits_sha256_f32le`.
- Compact evidence (`gdn-layer.json`, `memcheck.json`, `graph-prefix-{0,4096,8192}.json`, `benchmark-summary.json`, `nsys-{base,tp2}-summary.json`) is archived under `reports/fixes/f024b2-evidence/`; raw logits (`bench-*.json`), per-run manifests, and Nsight SQLite traces (`nsys-{base,tp2}/trace.sqlite`) remain local under `engine/build/f024b2-evidence/`.
