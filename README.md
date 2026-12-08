# SM120 Engine

SM120 Engine is an experimental inference engine for NVIDIA Blackwell **SM120** GPUs. It combines a standalone C++ runtime with CUDA kernels, memory layouts and execution strategies developed for this architecture. The current research target is **Qwen4-35B-A3B**, with Qwen3-8B retained as a numerical and regression control.

The project is research software. Its benchmarks describe specific checkpoints, hardware, precision and test conditions; they are not general throughput guarantees. Model weights are not included in this repository.

## What is on `main`

The Mission 13 code on `main` runs the full 40-layer text graph of the Feyd89 Qwen4-35B-A3B NVFP4 checkpoint and generates tokens autonomously. It includes a CPU reference, a CUDA path using two GPUs, resident routed-expert weights, GPU residual transfers over PCIe P2P, CUDA MoE subgraphs and chunked prefill. Execution is still partly hybrid: embedding, PLE and some sub-operations cross the host boundary. The experimental W4A4 expert path and faster numerical configurations have separate qualification limits.

For the specific short Mission 13 test on **two NVIDIA RTX 5080 16 GiB GPUs**, using Feyd89 revision `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`, a 10-ID prompt and eight generated IDs, the `generate-m13-residual` path measured a median decode latency of **28.37 ms/token** across three runs, excluding model loading. At 4,096 input IDs and chunk size 32, the reported prefill time including the head and first-token selection was **79.954 s**, with eight IDs generated. These are different measurements: prefill is not decode. See the [benchmark conditions and results](reports/mission-13/benchmark.md), [execution boundaries](reports/mission-13/device-residency.md), and [independent verification](reports/mission-13/independent.md).

The eight generated IDs and 248,320 logits matched the paired fast M12 reference in the reported test. That does not establish full numerical parity with CapyFlash or general model quality; the [forced-history ablations](reports/mission-13/qwen4-ablation-results.md) document changes in logits and expert selection.

## Research beyond `main`

Later fixes are published on separate branches and are **not part of `main`**. For example, [F023D9D](https://github.com/shykrox/sm120-engine/blob/591f2a7a2b86b5884915d1f4a88c0b6144e8f12c/reports/fixes/f023d9d.md) explores resident DDTree execution and DFlash2 for Qwen4. Its reported three-run greedy medians were approximately **90.2 tokens/s** on four prompts; that steady-state benchmark excludes the first 15 decode steps and is not directly paired with its speculative-generation measurements. The DFlash2 draft retains the numerical qualification limits described in that report.

[F024A2](https://github.com/shykrox/sm120-engine/blob/ce7882981e520c8989f6f20d41f00ed6dfe73c44/reports/fixes/f024a2.md) investigates an output-sharded two-GPU GDN projection. Its short, 4K and 8K forced-history witnesses preserved the checked logits and states bit for bit, but the isolated projection benchmark was slower than the historical kernel. It remains experimental and is not an end-to-end TP2 implementation.

## Reproduction and documentation

The published measurements were obtained on Fedora with two RTX 5080 GPUs and the local Feyd89 checkpoint. Reproduction requires compatible NVIDIA drivers and CUDA tooling, the separately obtained model pack, sufficient GPU and host memory, and the dependencies described in the relevant report. Historical scripts and container images may depend on local artifacts, paths or previously built environments; a fresh-clone startup command has not yet been verified.

- [Engine documentation](engine/README.md) and [Mission 13 campaign](reports/mission-13/campaign.md)
- [Benchmark methodology and measurements](reports/mission-13/benchmark.md)
- [Source inventory and pinned references](sources/README.md)
- [Third-party license audit](audit/licenses/components.md) and [reuse notes](audit/licenses/reuse.md)

## License status

A repository-wide license has not yet been declared. Apache-2.0 is under consideration, pending a file-level review of third-party provenance and any required notices. Model checkpoints, tokenizer files and external dependencies have their own terms.
