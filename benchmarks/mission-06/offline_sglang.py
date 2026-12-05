"""Measure single-request generation through the pinned SGLang offline engine."""
import argparse
import json
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/src/checkpoints/Qwen3-8B")
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 1024, 4096])
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.78)
    parser.add_argument("--max-running-requests", type=int)
    parser.add_argument("--logprobs", action="store_true")
    parser.add_argument("--modelopt", action="store_true")
    parser.add_argument("--kv-dtype", choices=("bf16", "fp8_e4m3"), default="bf16")
    args = parser.parse_args()
    if min(*args.lengths, args.generate, args.trials) < 1:
        parser.error("lengths, generation budget and trials must be positive")

    import sglang as sgl

    starts = perf_counter()
    engine = sgl.Engine(
        model_path=args.model, tp_size=args.tp, dtype="bfloat16",
        quantization="modelopt_fp4" if args.modelopt else None,
        kv_cache_dtype=args.kv_dtype,
        context_length=max(args.lengths) + args.generate + 32,
        mem_fraction_static=args.memory_fraction, max_running_requests=args.max_running_requests,
        disable_cuda_graph=True,
        disable_radix_cache=True, disable_custom_all_reduce=True,
        stream_interval=1, log_level="warning",
    )
    load_seconds = perf_counter() - starts
    output = {"load_seconds": load_seconds, "settings": vars(args), "trials": []}
    try:
        # Amortize first-request initialization outside the recorded trials.
        engine.generate(input_ids=[155, 284, 220, 17], sampling_params={"temperature": 0, "max_new_tokens": 2})
        for length in args.lengths:
            ids = ([155, 284, 220, 17] * ((length + 3) // 4))[:length]
            for _ in range(args.trials):
                start = perf_counter()
                times = []
                for item in engine.generate(input_ids=ids, stream=True, return_logprob=args.logprobs, sampling_params={
                    "temperature": 0, "max_new_tokens": args.generate,
                    "stop_token_ids": [151643, 151645],
                }):
                    current = item["output_ids"]
                    if len(current) == len(times):
                        continue
                    if len(current) != len(times) + 1:
                        raise ValueError("SGLang coalesced multiple tokens in one reported event")
                    times.append((perf_counter() - start) * 1000)
                if not times:
                    raise ValueError("SGLang produced no token event")
                output["trials"].append({
                    "prompt_tokens": length, "ttft_ms": times[0], "generated_ids": current,
                    "decode_step_ms": [b-a for a, b in zip(times, times[1:])],
                    "output_token_logprobs": item["meta_info"].get("output_token_logprobs"),
                })
    finally:
        engine.shutdown()
    print("M06_RESULT=" + json.dumps(output, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
