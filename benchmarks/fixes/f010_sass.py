"""Extract instruction counts for kernels observed in a CapyFlash Nsight trace."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sqlite3
import subprocess

IMAGE='711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60'
CAPY='/srv/ai/engines/capy-flash/v0.17.1'

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 db=sqlite3.connect(f'file:{a.trace.resolve()}?mode=ro',uri=True)
 patterns=['%moe_bank_gate_up_kernel%','%moe_bank_down_kernel%','%hc_down_h2048_kernel%','%hc_up_mix_h2048_kernel%','%q8_a16_warp_row_kernel%','%q6_a16_simt_kernel%']
 result={}
 for pat in patterns:
  r=db.execute('''select m.value,d.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds d on k.demangledName=d.id join StringIds m on k.mangledName=m.id where d.value like ? limit 1''',(pat,)).fetchone()
  if not r: result[pat]={'observed':False};continue
  cmd=['podman','run','--rm','--network=none','--pull=never','--read-only','-v',f'{CAPY}:/opt/capy:ro,z','--entrypoint','/usr/local/cuda/bin/cuobjdump',IMAGE,'--dump-sass','--function',r[0],'/opt/capy/bin/ninfer-serve']
  x=subprocess.run(cmd,capture_output=True,text=True,check=True)
  opcodes=Counter()
  for line in x.stdout.splitlines():
   m=re.search(r'/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)\s',line)
   if m: opcodes[m.group(1).split('.')[0]]+=1
  if not opcodes: raise RuntimeError(f'no SASS for {r[0]}: {x.stderr}')
  result[pat]={'observed':True,'demangled':r[1],'mangled':r[0],'instruction_count':sum(opcodes.values()),'opcodes':dict(opcodes)}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
