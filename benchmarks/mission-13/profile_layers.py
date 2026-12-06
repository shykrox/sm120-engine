"""Attribute CUDA API submissions and their activity to NVTX layer ranges."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--position", type=int, default=16)
    args = parser.parse_args()
    with sqlite3.connect(f"file:{args.trace.resolve()}?mode=ro", uri=True) as db:
        tokens = db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='token' ORDER BY start").fetchall()
        begin, end, tid = tokens[args.position]
        rows = db.execute("""SELECT start,end,text FROM NVTX_EVENTS WHERE globalTid=? AND start>=?
                             AND end<=? AND text IS NOT NULL AND text!='token' ORDER BY start,end DESC""",
                          (tid, begin, end)).fetchall()
        layers = [(start, stop) for start, stop, name in rows if name == "layer"]
        if len(layers) != 40:
            raise ValueError(f"expected 40 layer ranges, received {len(layers)}")
        api = db.execute("""SELECT r.start,r.end,r.correlationId,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                            JOIN StringIds s ON s.id=r.nameId WHERE r.globalTid=? AND r.start>=? AND r.end<=?""",
                         (tid, begin, end)).fetchall()
        copies = db.execute("""SELECT start,end,bytes,copyKind,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY
                               WHERE start>=? AND end<=?""", (begin, end)).fetchall()
        kernels = db.execute("""SELECT start,end,correlationId,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL
                                WHERE start>=? AND end<=?""", (begin, end)).fetchall()
        graph_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'"
        ).fetchone()
        graphs = (db.execute("SELECT start,end,deviceId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start>=? AND end<=?",
                             (begin, end)).fetchall() if graph_table else [])


    ranges = {}
    for start, stop, name in rows:
        layer = next((i for i, (a, b) in enumerate(layers) if a <= start and stop <= b), None)
        ranges[start, stop, name] = layer
    stages = {}
    unmatched_copies = 0
    totals = Counter()
    attribution = {}
    for start, end, correlation, name in api:
        candidates = [r for r in ranges if r[0] <= start and end <= r[1]]
        scope = min(candidates, key=lambda x: x[1] - x[0]) if candidates else (0, 0, "orchestration")
        key = (ranges.get(scope), scope[2])
        attribution[correlation] = key
        counters = stages.setdefault(key, Counter())
        if "Synchronize" in name:
            counters["sync_calls"] += 1
        if "Launch" in name:
            counters["launch_calls"] += 1
        if "GraphLaunch" in name:
            counters["graph_launch_calls"] += 1
    for start, end, count, kind, correlation in copies:
        totals[f"copy_{kind}_bytes"] += count
        if correlation not in attribution:
            unmatched_copies += 1
            continue
        row = stages[attribution[correlation]]
        row[f"copy_{kind}_bytes"] += count
        row[f"copy_{kind}_calls"] += 1
    for _, _, correlation, node in kernels:
        if correlation in attribution:
            stages[attribution[correlation]]["device_kernels"] += 1
        if node:
            totals["graph_node_kernels"] += 1
    totals["device_kernels"] = len(kernels)
    totals["device_graph_activities"] = len(graphs)
    totals["device_graph_ns"] = sum(end - start for start, end, _ in graphs)
    totals["device_copies"] = len(copies)
    totals["unmatched_copies"] = unmatched_copies
    print(json.dumps({"position_index": args.position, "layer_count": len(layers),
                      "totals": totals, "layers": [
                          {"layer": layer, "stage": stage, **metrics}
                          for (layer, stage), metrics in stages.items() if metrics
                      ]}, indent=2))


if __name__ == "__main__":
    main()
