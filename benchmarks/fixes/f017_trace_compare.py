"""Compare instrumented HC/projection vectors and the localized alpha witness."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('log',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
if a.output.exists(): p.error('output must be new')
vectors={}; alpha=set(); prep=set()
for line in a.log.read_text().splitlines():
    if line.startswith('F017_VECTOR,'):
        _,path,pos,name,bits=line.split(',',4)
        vectors.setdefault((path,int(pos),name),set()).add(bits)
    elif line.startswith('F007_GDN_ALPHA,17,17,1,27,'): alpha.add(line)
    elif line.startswith('F017_PREP layer=17 position=17 '): prep.add(line)
rows=[]
for pos in (17,18):
    for name in ('hc','a','b','qkv','z'):
        host=vectors.get(('host',pos,name),set()); gpu=vectors.get(('gpu',pos,name),set())
        rows.append({'position':pos,'tensor':name,'host_unique':len(host),'gpu_unique':len(gpu),
                     'host_values_in_gpu':bool(host) and host.issubset(gpu),
                     'elements':len(next(iter(host)))//8 if host else None})
if not alpha: raise SystemExit('missing alpha witness')
a.output.write_text(json.dumps({'vectors':rows,'alpha_witness':sorted(alpha),
    'preparation':sorted(prep)},indent=2)+'\n')
print('vectors:',len(rows),'all host values observed on GPU:',all(r['host_values_in_gpu'] for r in rows))
