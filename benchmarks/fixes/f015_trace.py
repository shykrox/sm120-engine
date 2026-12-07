"""Summarize host launches in a profiled Qwen4 token and its first layer."""
import argparse
import collections
import json
from pathlib import Path
import sqlite3

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('sqlite', type=Path)
p.add_argument('--position', type=int, default=16)
a = p.parse_args()
db = sqlite3.connect(f'file:{a.sqlite.resolve()}?mode=ro', uri=True)
tokens = db.execute("select start,end from NVTX_EVENTS where text='token' order by start").fetchall()
start, end = tokens[a.position]
layers = db.execute("select start,end from NVTX_EVENTS where text='layer' and start>=? and end<=? order by start", (start, end)).fetchall()
if len(layers) != 40:
    raise SystemExit(f'expected 40 layers, found {len(layers)}')
def calls(begin, finish):
    return db.execute('''select s.value,r.end-r.start from CUPTI_ACTIVITY_KIND_RUNTIME r
        join StringIds s on s.id=r.nameId where r.start>=? and r.end<=?''', (begin, finish)).fetchall()
def summary(rows):
    count = collections.Counter(name for name, _ in rows)
    selected = {name: n for name, n in count.items() if 'cudaLaunchKernel' in name or 'cudaGraphLaunch' in name or 'cudaStreamSynchronize' in name}
    graph_us = [duration / 1000 for name, duration in rows if 'cudaGraphLaunch' in name]
    return {'calls': selected, 'graph_launch_us': graph_us}
l0, l1 = layers[0]
launches = db.execute("""select r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r
    join StringIds s on s.id=r.nameId where r.start>=? and r.end<=?
    and s.value like 'cudaGraphLaunch%'""", (l0,l1)).fetchall()
graph_kernels = None
if len(launches) == 1:
    kernels = db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=?", launches[0]).fetchall()
    if kernels:
        graph_kernels = {'count': len(kernels), 'visible_kernel_span_ns': max(b for _, b in kernels)-min(a for a, _ in kernels),
                         'kernel_sum_ns': sum(b-a for a, b in kernels)}
print(json.dumps({'token_position': a.position, 'token_wall_ns': end-start,
                  'layer0_host_ns': l1-l0, 'token': summary(calls(start,end)),
                  'layer0': summary(calls(l0,l1)), 'layer0_graph_kernels': graph_kernels}, indent=2))
