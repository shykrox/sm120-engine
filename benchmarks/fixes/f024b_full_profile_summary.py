"""Summarize an instrumented complete Qwen4 run without summing overlap as wall time."""
import argparse
import json
from pathlib import Path
import sqlite3
p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
c=sqlite3.connect(f'file:{a.sqlite.resolve()}?mode=ro',uri=True)
q=('select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName '
   "where k.deviceId=? and s.value='recurrence' order by k.start")
left=list(c.execute(q,(0,)));right=list(c.execute(q,(1,)))
overlap=[max([max(0,min(x[1],y[1])-max(x[0],y[0])) for x in left if x[0]<y[1] and x[1]>y[0]] or [0]) for y in right]
r={'scope':'instrumented full forward, 10 prompt IDs and 4 emissions; not normal performance',
   'kernel_count':c.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0],
   'recurrence':{'gpu0_count':len(left),'gpu1_count':len(right),'gpu1_with_gpu0_overlap':sum(x>0 for x in overlap),'overlap_ns':sum(overlap)},
   'top_kernel_sums':[{'name':name,'count':count,'sum_ns':total} for name,count,total in c.execute('select s.value,count(*),sum(k.end-k.start) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName group by 1 order by 3 desc limit 10')],
   'peer_copies':[{'src_gpu':src,'dst_gpu':dst,'bytes_each':size,'count':count} for src,dst,size,count in c.execute('select srcDeviceId,dstDeviceId,bytes,count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=10 group by 1,2,3')]}
a.output.write_text(json.dumps(r,indent=2)+'\n')
