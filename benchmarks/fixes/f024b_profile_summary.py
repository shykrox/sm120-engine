"""Summarize overlap and peer copies from a targeted F024B Nsight SQLite trace."""
import argparse
import json
from pathlib import Path
import sqlite3
p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
c=sqlite3.connect(f'file:{a.sqlite.resolve()}?mode=ro',uri=True)
q=('select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName '
   'where k.deviceId=? and s.value=? order by k.start')
result={'scope':'instrumented standalone mixed baseline/TP2 GDN fixture; not end-to-end inference','overlap':{},'peer_copies':[]}
for name in ('recurrence','q8_rows_grouped','convolve','rms_gate'):
    left=list(c.execute(q,(0,name)));right=list(c.execute(q,(1,name)))
    overlaps=[max([max(0,min(x[1],y[1])-max(x[0],y[0])) for x in left if x[0]<y[1] and x[1]>y[0]] or [0]) for y in right]
    result['overlap'][name]={'gpu0_kernels':len(left),'gpu1_kernels':len(right),
                             'gpu1_with_same_name_overlap':sum(x>0 for x in overlaps),
                             'total_overlap_ns':sum(overlaps)}
for src,dst,size,count,avg_ns in c.execute('select srcDeviceId,dstDeviceId,bytes,count(*),avg(end-start) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=10 group by 1,2,3'):
    result['peer_copies'].append({'src_gpu':src,'dst_gpu':dst,'bytes_each':size,'count':count,'mean_duration_ns':avg_ns})
a.output.write_text(json.dumps(result,indent=2)+'\n')
