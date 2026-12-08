# Four-over-Six removal: Qwen4 end-to-end check

Base: `main` c8f86536acd6cb911f4a0c802f96e53f28372fa0. The previously reviewed removal proposal was applied; the launcher now additionally rejects the former `--fouroversix` option, including its `=...` spelling, before launching any backend. The adaptive CPU/CUDA implementations, dedicated test/oracle and their build/runtime/profile consumers are removed. Standard NVFP4 remains. Historical M04 records containing adaptive fields can still be read; those parser names do not implement or select the recipe. Historical Git commits and reports remain available; this changes the distributed tree, not history.

## Matched real-model test

Both binaries were built from the same `main` revision with the same CUDA image and compiler; the candidate additionally contains the removal. Both ran `generate-m13-residual` (ordinary Qwen4 NVFP4 weights with W4A16 experts; not `generate-m13-residual-w4a4`) on the same existing Feyd89 pack `qwen4_35b_a3b_nvfp4_a16_vision.ninfer` and its existing second part, historical source revision `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. The pack was reused, not downloaded or modified. The supplied SHA256SUMS lists main part `dfaf80ed233c9efb19823642157e2d8ba434c120aa53e946911ccbc75f8f28c3` and second part `0a97fd28e3e1122cb57d96a64c09dd6dd5b869844aa6a3bca7a93727b56db71b`; these are recorded source metadata, not newly computed hashes. Hardware: two RTX 5080, driver 620.73.04, CUDA image 13.5.0. No speculation; prefill chunk 32; 32 greedy emissions requested and obtained. Inputs are the deterministic ten-ID pattern in `benchmarks/mission-12/run_profile.py`, repeated to the desired context length; the 8K input is a repeated synthetic history, not a natural-language quality benchmark.

| Input IDs | Pack loaded | Generated IDs | Final logits |
|---:|---|---|---|
| 10 | both runs | 32/32 identical | 248,320/248,320 bit-identical |
| 8192 | both runs | 32/32 identical | 248,320/248,320 bit-identical |

JSON prints FP32 with `max_digits10`; the comparison parses finite values and compares reconstructed little-endian FP32 bytes. Input hashes, all emitted IDs, logit hashes, binary hashes and run status are in [fouroversix-removal.json](fouroversix-removal.json). The CLI exposes **the last logit vector only**: this does not establish bitwise equality of all 32 intermediate logit vectors. Matching IDs and last logits on two histories is not general numerical, quality or performance qualification. No performance claim is derived from these single runs.

The standard build targets `all cuda prepack qwen4 qwen4-cuda test` succeeded for the candidate, and the 11-case Qwen4 fixture suite passed. The wrapper rejects both `--fouroversix` and `--fouroversix=1`; the runtime and packer reject the former option. The wrapper rejection has a regression test. A search of executable engine and benchmark sources found no remaining adaptive selector or implementation; the only remaining algorithm-related names are tests for explicit rejection and backwards-compatible readers of archived diagnostic fields. Existing packed weights cannot be identified as having previously used Four-over-Six from this removal alone.

## Reproduction

Use separate clean worktrees for `main` and this commit, preserving the original pack. Build each with:

```sh
bash engine/tools/build.sh -j3 BUILD=build/fos-e2e all cuda prepack qwen4 qwen4-cuda test
python3 -B engine/tests/qwen4_test.py engine/build/fos-e2e/sm120-qwen4
```

Run the following command separately from each worktree, choosing a distinct, nonexistent output directory and JSON path for every run. The runner coordinates GPU use with the existing production guard. Repeat with `CONTEXT=10` and `CONTEXT=8192`:

```sh
PACK=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
python3 -B benchmarks/mission-12/run_profile.py engine/build/fos-e2e/sm120-qwen4-cuda \
  "$PACK" "$OUT_DIR" --mode generate-m13-residual --context "$CONTEXT" \
  --tokens 32 --prefill-chunk 32 --timeout 800 > "$OUT_JSON"
```

Then use the candidate worktree's comparator:

```sh
python3 -B engine/tests/compare_fouroversix_removal.py "$BASE_JSON" "$CANDIDATE_JSON" --context "$CONTEXT"
python3 -B -m unittest engine.tests.test_removed_fouroversix
```

The four full output JSON files, guarded-run manifests and build logs are retained locally under ignored `engine/build/fouroversix-e2e/`. No model weights, binary or large trace is published. There was no change to the global licence or Qwen4 provenance. Prior provenance remains unresolved; this removal does not license the rest of the repository.
