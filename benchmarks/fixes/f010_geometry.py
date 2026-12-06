"""Summarize geometry of observed kernels within CapyFlash decode NVTX rounds."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 c=sqlite3.connect(f'file:{a.trace.resolve()}?mode=ro',uri=True)
 generation=c.execute("""select n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value)='generate' and n.end is not null order by n.start desc limit 1""").fetchone()
 if not generation: raise ValueError('missing generate range')
 rounds=c.execute("""select n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id where coalesce(n.text,s.value)='decode.ordinary_round' and n.end is not null and n.start>=? and n.end<=? order by n.start desc limit 31""",generation).fetchall()
 if len(rounds)!=31: raise ValueError(f'expected 31 decode rounds, got {len(rounds)}')
 rows=c.execute('''select k.start,k.end,k.deviceId,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.start>=? and k.end<=?''',(min(r[0] for r in rounds),max(r[1] for r in rounds))).fetchall()
 out=defaultdict(Counter)
 for r in rows:
  if not any(r[0]>=a and r[1]<=b for a,b in rounds):continue
  name=r[3].split('(')[0];out[name][tuple(r[4:])]+=1
 result={k:[{'grid':v[:3],'block':v[3:6],'registers_per_thread':v[6],'static_shared_bytes':v[7],'dynamic_shared_bytes':v[8],'count':count} for v,count in counts.most_common(6)] for k,counts in out.items()}
 a.output.write_text(json.dumps({'scope':'last 31 NVTX decode rounds; eager instrumented path','kernels':result},indent=2)+'\n')
if __name__=='__main__':main()
