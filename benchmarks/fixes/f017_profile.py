"""Summarize copies inside one NVTX prefill chunk and instrumented host scopes."""
import argparse
import collections
import json
from pathlib import Path
import sqlite3

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('sqlite',type=Path);p.add_argument('stderr',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
if a.output.exists(): p.error('output must be new')
db=sqlite3.connect(f'file:{a.sqlite.resolve()}?mode=ro',uri=True)
ranges=db.execute("select start,end from NVTX_EVENTS where text='chunk' order by start").fetchall()
if len(ranges)!=1: raise SystemExit(f'expected one prefill chunk, got {len(ranges)}')
start,end=ranges[0]
enum={row[0]:row[1] for row in db.execute('select * from ENUM_CUDA_MEMCPY_OPER')}
copies=[]
for kind,count,bytes_,duration in db.execute('''select copyKind,count(*),sum(bytes),sum(end-start)
 from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and end<=? group by copyKind''',(start,end)):
    copies.append({'kind':enum.get(kind,str(kind)),'count':count,'bytes':bytes_,'sum_duration_ns':duration})
scopes=collections.defaultdict(lambda:{'count':0,'inclusive_ns':0,'exclusive_ns':0})
for line in a.stderr.read_text().splitlines():
    if not line.startswith('M12WALL,prefill-chunk,'): continue
    fields=line.split(',')
    if len(fields)!=9: raise SystemExit('malformed profiling row')
    _,phase,pos,layer,name,inclusive,exclusive,minor,major=fields
    item=scopes[name];item['count']+=1;item['inclusive_ns']+=int(inclusive);item['exclusive_ns']+=int(exclusive)
a.output.write_text(json.dumps({'scope':'one instrumented NVTX prefill chunk; copy durations may overlap',
 'chunk_wall_ns':end-start,'copies':copies,'host_scopes':dict(scopes)},indent=2)+'\n')
print('chunk ms:',(end-start)/1e6,'copy categories:',len(copies))
