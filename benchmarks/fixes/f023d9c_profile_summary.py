"""Summarize Nsight Systems SQLite exports; P2P counters are reported by the harness."""
import argparse
import json
import sqlite3
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('trace', type=Path)
args = parser.parse_args()
with sqlite3.connect(f'file:{args.trace.resolve()}?mode=ro', uri=True) as db:
    copies = {label: {'count': count, 'bytes': size} for label, count, size in db.execute(
        'select e.label,count(*),sum(m.bytes) from CUPTI_ACTIVITY_KIND_MEMCPY m '
        'left join ENUM_CUDA_MEMCPY_OPER e on m.copyKind=e.id group by m.copyKind')}
    api = dict(db.execute("select s.value,count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r "
                          "join StringIds s on r.nameId=s.id where s.value like '%Synchronize%' "
                          "or s.value like '%Malloc%' or s.value like '%Free%' "
                          "or s.value like '%MemcpyPeer%' group by s.value"))
    kernels = db.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]
print(json.dumps({'copies': copies, 'api': api, 'physical_kernels': kernels}, indent=2))
