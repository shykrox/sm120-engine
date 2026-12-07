"""Summarize two Nsight SQLite exports; GPU durations are summed, not wall time."""
import argparse
import json
from pathlib import Path
import sqlite3

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('reference', type=Path)
p.add_argument('resident', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
if a.output.exists():
    p.error('refusing to overwrite output')

def summarize(path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    copies = [{'kind': kind, 'count': count, 'bytes': size} for kind, count, size in db.execute('''
        SELECT e.label, COUNT(*), SUM(k.bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY k
        LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON k.copyKind=e.id GROUP BY k.copyKind''')]
    transfers_by_size = [{'kind': kind, 'bytes_each': size, 'count': count, 'sum_gpu_ns': duration}
                         for kind, size, count, duration in db.execute('''
        SELECT e.label, k.bytes, COUNT(*), SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_MEMCPY k
        LEFT JOIN ENUM_CUDA_MEMCPY_OPER e ON k.copyKind=e.id
        WHERE k.bytes IN (4,8,896,28672,57344,496640,3476480)
        GROUP BY k.copyKind,k.bytes''')]
    sync = {name: count for name, count in db.execute('''
        SELECT s.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE s.value LIKE '%Synchronize%' GROUP BY s.value''')}
    kernels = [{'name': name, 'count': count, 'sum_gpu_ns': duration} for name, count, duration in db.execute('''
        SELECT s.value, COUNT(*), SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.demangledName WHERE s.value LIKE '%q6_vocabulary%'
        OR s.value LIKE '%draft_unpack%' OR s.value LIKE '%draft_tile_top%'
        OR s.value LIKE '%draft_shard_top%' OR s.value LIKE '%draft_merge_top%'
        OR s.value LIKE '%top_candidate_tiles%' OR s.value LIKE '%top_candidates%'
        OR s.value LIKE '%select_path_float%'
        GROUP BY s.value''')]
    return {'copies': copies, 'transfers_by_size': transfers_by_size,
            'host_synchronizations': sync, 'head_kernels': kernels}

a.output.write_text(json.dumps({'scope': 'whole instrumented process including loading, warmup, prompt, draft and 16 emitted tokens; GPU durations may overlap',
                                'reference': summarize(a.reference), 'resident': summarize(a.resident)}, indent=2) + '\n')
