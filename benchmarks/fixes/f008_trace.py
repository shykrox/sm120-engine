"""Summarize measured CUDA kernels and GPU overlap for one NVTX token."""
import argparse
import collections
import json
from pathlib import Path
import sqlite3


def intervals_union(items):
    result = []
    for a, b in sorted(items):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite', type=Path)
    p.add_argument('--position', type=int, default=16)
    args = p.parse_args()
    db = sqlite3.connect(f'file:{args.sqlite.resolve()}?mode=ro', uri=True)
    tokens = db.execute("select start,end from NVTX_EVENTS where text='token' order by start").fetchall()
    a, b = tokens[args.position]
    rows = db.execute('''select k.start,k.end,k.deviceId,s.value,k.graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL k
                       join StringIds s on s.id=k.shortName where k.start>=? and k.end<=?''', (a, b)).fetchall()
    groups = collections.defaultdict(lambda: {'count': 0, 'sum_ns': 0, 'gpu_ns': collections.Counter()})
    by_device = collections.defaultdict(list)
    for start, end, device, name, node in rows:
        name = name.split('(')[0]
        g = groups[name]; g['count'] += 1; g['sum_ns'] += end-start; g['gpu_ns'][str(device)] += end-start
        by_device[device].append((start,end))
    merged = {d: intervals_union(v) for d,v in by_device.items()}
    overlap = sum(max(0,min(b1,b2)-max(a1,a2)) for a1,b1 in merged.get(0,[]) for a2,b2 in merged.get(1,[]))
    union = lambda v: sum(y-x for x,y in v)
    print(json.dumps({'token_index': args.position, 'token_wall_ns': b-a, 'kernel_count':len(rows),
                      'device_kernel_union_ns': {str(d):union(v) for d,v in merged.items()},
                      'both_gpu_kernel_overlap_ns':overlap,
                      'groups':dict(sorted(groups.items(), key=lambda item:-item[1]['sum_ns']))}, indent=2))


if __name__ == '__main__':
    main()
