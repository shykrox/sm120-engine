"""Summarize paired Q8 kernels and peer traffic from an Nsight Systems SQLite export."""
import json
from pathlib import Path
import sqlite3
import sys
c=sqlite3.connect(f'file:{Path(sys.argv[1]).resolve()}?mode=ro', uri=True)
query="""select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.deviceId=? and k.gridX=128 and s.value='q8_rows_aligned' order by k.start"""
a=list(c.execute(query,(0,)));b=list(c.execute(query,(1,)))
if len(a)!=len(b) or len(a)!=8:raise SystemExit('unexpected Q8 kernel counts')
pairs=[{'gpu0_ns':x[1]-x[0],'gpu1_ns':y[1]-y[0],'overlap_ns':max(0,min(x[1],y[1])-max(x[0],y[0]))} for x,y in zip(a,b)]
peer=[{'from_gpu':x,'to_gpu':y,'bytes_each':size,'count':n} for x,y,size,n in c.execute('select srcDeviceId,dstDeviceId,bytes,count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=10 group by 1,2,3')]
Path(sys.argv[2]).write_text(json.dumps({'scope':'instrumented real-weight projection component; not a model benchmark','pairs':pairs,'peer_copies':peer},indent=2)+'\n')
