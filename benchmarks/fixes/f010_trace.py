"""Summarize observed CapyFlash NVTX decode rounds in an Nsight SQLite export."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def overlap(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--rounds', type=int, default=31, help='last decode rounds (32 emitted tokens include one prefill token)')
    a = p.parse_args()
    db = sqlite3.connect(f'file:{a.sqlite.resolve()}?mode=ro', uri=True)
    generation = db.execute("""select n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id
        where coalesce(n.text,s.value)='generate' and n.end is not null order by n.start desc limit 1""").fetchone()
    if not generation:
        raise ValueError('missing generate range')
    ranges = db.execute("""select n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id
        where coalesce(n.text,s.value)='decode.ordinary_round' and n.end is not null
        and n.start>=? and n.end<=? order by n.start desc limit ?""", (*generation, a.rounds)).fetchall()
    if len(ranges) != a.rounds:
        raise ValueError(f'expected {a.rounds} rounds, found {len(ranges)}')
    kernels = db.execute('''select k.start,k.end,k.deviceId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds s on k.demangledName=s.id where k.start>=? and k.end<=? order by k.start''',
        (min(x[0] for x in ranges), max(x[1] for x in ranges))).fetchall()
    copies = db.execute('''select start,end,deviceId,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY
        where start>=? and end<=? order by start''',
        (min(x[0] for x in ranges), max(x[1] for x in ranges))).fetchall()
    calls = db.execute('''select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r
        join StringIds s on s.id=r.nameId where r.start>=? and r.end<=?''',
        (min(x[0] for x in ranges), max(x[1] for x in ranges))).fetchall()
    copy_labels = dict(db.execute('select id,label from ENUM_CUDA_MEMCPY_OPER').fetchall())
    results=[]
    for start,end in reversed(ranges):
        selected=[k for k in kernels if k[0]>=start and k[1]<=end]
        cp=[k for k in copies if k[0]>=start and k[1]<=end]
        api=[k for k in calls if k[0]>=start and k[1]<=end]
        copy_types=defaultdict(lambda:[0,0])
        for item in cp:
            slot=copy_types[copy_labels.get(item[4],str(item[4]))];slot[0]+=1;slot[1]+=item[3]
        dev={d:union([(k[0],k[1]) for k in selected if k[2]==d]) for d in (0,1)}
        groups=defaultdict(lambda: [0,0])
        for k in selected:
            name=k[3]; name=name.split('(')[0]
            groups[name][0]+=1; groups[name][1]+=k[1]-k[0]
        results.append({'duration_ns':end-start,'kernel_count':len(selected),'copy_count':len(cp),
            'copy_bytes':sum(k[3] for k in cp), 'kernel_union_ns':{str(d):sum(y-x for x,y in dev[d]) for d in dev},
            'both_gpu_overlap_ns':overlap(dev[0],dev[1]),'families':dict(groups),
            'copy_types':dict(copy_types),'api_calls':dict(Counter(k[2] for k in api))})
    families={}
    for name in set().union(*(r['families'] for r in results)):
        families[name]={'median_count':statistics.median(r['families'].get(name,[0,0])[0] for r in results),
                        'median_sum_ns':statistics.median(r['families'].get(name,[0,0])[1] for r in results)}
    out={'rounds':len(results),'scope':'last NVTX decode.ordinary_round intervals; kernel sums may overlap; incomplete GPU events crossing NVTX bounds excluded',
         'median_duration_ns':statistics.median(r['duration_ns'] for r in results),
         'median_kernel_count':statistics.median(r['kernel_count'] for r in results),
         'median_copy_count':statistics.median(r['copy_count'] for r in results),
         'median_copy_bytes':statistics.median(r['copy_bytes'] for r in results),
         'median_both_gpu_overlap_ns':statistics.median(r['both_gpu_overlap_ns'] for r in results),
         'families':dict(sorted(families.items(),key=lambda x:-x[1]['median_sum_ns'])), 'rounds_raw':results}
    out['copy_types']={name:{'median_count':statistics.median(r['copy_types'].get(name,[0,0])[0] for r in results),
                            'median_bytes':statistics.median(r['copy_types'].get(name,[0,0])[1] for r in results)}
                       for name in set().union(*(r['copy_types'] for r in results))}
    out['api_calls']={name:statistics.median(r['api_calls'].get(name,0) for r in results)
                      for name in set().union(*(r['api_calls'] for r in results))}
    a.output.write_text(json.dumps(out,indent=2)+'\n')

if __name__ == '__main__': main()
