"""Summarize CUDA copies and synchronizations within one recorded prefill chunk."""
import argparse
import json
from pathlib import Path
import sqlite3
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('sqlite',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
if a.output.exists(): p.error('output must be new')
db=sqlite3.connect(f'file:{a.sqlite.resolve()}?mode=ro',uri=True)
ranges=db.execute("select start,end from NVTX_EVENTS where text='chunk' order by start").fetchall()
if len(ranges)!=1: raise SystemExit(f'expected one prefill chunk, got {len(ranges)}')
start,end=ranges[0]
names={row[0]:row[1] for row in db.execute('select * from ENUM_CUDA_MEMCPY_OPER')}
rows=db.execute('''select copyKind,srcDeviceId,dstDeviceId,count(*),sum(bytes),sum(end-start)
 from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? group by copyKind,srcDeviceId,dstDeviceId''',(start,end)).fetchall()
copies=[dict(kind=names.get(k,str(k)),src=src,dst=dst,count=c,bytes=b,sum_duration_ns=t) for k,src,dst,c,b,t in rows]
sync=db.execute('''select s.value,count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId
 where r.start>=? and r.end<=? and (s.value like '%Synchronize%' or s.value like '%StreamWaitEvent%') group by s.value''',(start,end)).fetchall()
a.output.write_text(json.dumps({'scope':'one instrumented chunk; copy durations may overlap','chunk_wall_ns':end-start,'copies':copies,'synchronizations':dict(sync)},indent=2)+'\n')
