"""Measure overlap of routed and shared kernels within captured Qwen4 MoE graphs."""

import argparse
from collections import defaultdict
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import sqlite3
from statistics import median

from f008_trace import intervals_union


def summarize(database, position):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        token = db.execute(
            "select start,end from NVTX_EVENTS where text='token' order by start limit 1 offset ?",
            (position,),
        ).fetchone()
        if token is None:
            raise ValueError(f'no NVTX token at position {position}')
        start, end = token
        kernels = db.execute('''
            select k.start,k.end,k.deviceId,k.graphId,s.value
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
            where k.start>=? and k.end<=? and k.graphId is not null
        ''', (start, end)).fetchall()

    graphs = defaultdict(list)
    for begin, finish, device, graph, name in kernels:
        graphs[device, graph].append((begin, finish, name.split('(')[0]))

    samples = defaultdict(list)
    for (device, graph), nodes in graphs.items():
        joins = [(a, b) for a, b, name in nodes if name == 'combine_experts']
        if not joins:
            continue
        shared = [(a, b) for a, b, name in nodes if name.startswith('q8_rows') or name == 'shared_swiglu']
        routed = [(a, b) for a, b, name in nodes if name.startswith(('routed_', 'select_router'))
                  or name in ('round_routed_input', 'score_router', 'validate_route')]
        if len(shared) != 4 or len(routed) != 8 or len(joins) != 1:
            raise ValueError(f'GPU {device} graph {graph} has unexpected W4A16 MoE nodes')
        shared, routed = intervals_union(shared), intervals_union(routed)
        overlap = sum(max(0, min(b, d) - max(a, c)) for (a, b), (c, d) in product(shared, routed))
        duration = joins[0][1] - min(shared[0][0], routed[0][0])
        samples[device].append((overlap, duration))

    if not samples:
        raise ValueError('no W4A16 MoE graph nodes found in this token')
    return {
        'position': position,
        'token_wall_ns': end - start,
        'devices': {
            device: {
                'graphs': len(values),
                'graphs_overlapping': sum(overlap > 0 for overlap, _ in values),
                'overlap_total_ns': sum(overlap for overlap, _ in values),
                'moe_span_median_ns': median(duration for _, duration in values),
            }
            for device, values in sorted(samples.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sqlite', type=Path)
    parser.add_argument('--position', type=int, default=16)
    parser.add_argument('--require-overlap', action='store_true')
    args = parser.parse_args()
    if args.position < 0:
        parser.error('position must be nonnegative')
    result = summarize(args.sqlite, args.position)
    print(json.dumps(result, indent=2))
    if args.require_overlap and not all(item['graphs_overlapping'] for item in result['devices'].values()):
        raise SystemExit('captured routed/shared kernels did not overlap on every measured GPU')


if __name__ == '__main__':
    main()
