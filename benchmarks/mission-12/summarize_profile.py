"""Combine exclusive per-layer timing with interval unions from Nsight Systems."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


def union(intervals):
    total = 0
    boundary = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(boundary, start))
        boundary = max(boundary, end)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wall", type=Path)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    tokens = defaultdict(dict)
    prefill_head_ns = 0
    for line in args.wall.read_text().splitlines():
        if not line.startswith("M12WALL,"):
            continue
        _, phase, token, layer, name, wall, own, minor, major = line.split(",")
        if name == "head" and phase in {"prefill", "prefill-head"}:
            prefill_head_ns += int(wall)
            continue
        if phase not in {"prefill", "decode"}:
            continue
        row = tokens[phase, int(token)]
        row.setdefault("exclusive_ns", Counter())[name] += int(own)
        row.setdefault("inclusive_ns", Counter())[name] += int(wall)
        if name == "token":
            row.update(minor_faults=int(minor), major_faults=int(major))

    with sqlite3.connect(f"file:{args.sqlite.resolve()}?mode=ro", uri=True) as db:
        ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='token' ORDER BY start").fetchall()
        assert len(ranges) == len(tokens)
        for key, (start, end) in zip(sorted(tokens, key=lambda x: x[1]), ranges, strict=True):
            row = tokens[key]
            kernel = db.execute(
                "SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?",
                (start, end),
            ).fetchall()
            copies = db.execute(
                "SELECT start,end,deviceId,bytes,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?",
                (start, end),
            ).fetchall()
            row["gpu_kernel_count"] = len(kernel)
            row["gpu_copy_count"] = len(copies)
            row["gpu_kernel_union_ns"] = union((a, b) for a, b, _ in kernel)
            row["gpu_copy_union_ns"] = union((a, b) for a, b, *_ in copies)
            row["gpu_busy_union_ns"] = union((a, b) for a, b, *_ in kernel + copies)
            row["gpu_busy_by_device_ns"] = {
                dev: union((a, b) for a, b, d, *_ in kernel + copies if d == dev) for dev in (0, 1)
            }
            row["gpu_copy_bytes"] = Counter()
            for _, _, _, count, kind in copies:
                row["gpu_copy_bytes"][kind] += count
            api = db.execute("""
                SELECT s.value, r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON s.id=r.nameId
                WHERE r.start>=? AND r.end<=?
            """, (start, end)).fetchall()
            row["cuda_launch_calls"] = sum("Launch" in n for n, _, _ in api)
            row["cuda_sync_calls"] = sum("Synchronize" in n for n, _, _ in api)
            row["cuda_malloc_calls"] = sum("Malloc" in n for n, _, _ in api)
            row["cuda_sync_union_ns"] = union((a, b) for n, a, b in api if "Synchronize" in n)

    decode = [x for (p, _), x in tokens.items() if p == "decode"]
    median_ms = lambda values: statistics.median(values) / 1e6
    stages = set().union(*(row["exclusive_ns"] for row in decode))
    totals = {
        "decode_wall_median_ms": median_ms(r["inclusive_ns"]["token"] for r in decode),
        "decode_exclusive_medians_ms": {k: median_ms(r["exclusive_ns"][k] for r in decode) for k in sorted(stages)},
        "decode_gpu_union_ms": {k: median_ms(r[k] for r in decode) for k in
                                ("gpu_kernel_union_ns", "gpu_copy_union_ns", "gpu_busy_union_ns", "cuda_sync_union_ns")},
    }
    print(json.dumps({"decode_summary": totals, "prefill_head_ns": prefill_head_ns, "tokens": [
        {"phase": p, "position": i, **row} for (p, i), row in tokens.items()
    ]}, indent=2))


if __name__ == "__main__":
    main()
