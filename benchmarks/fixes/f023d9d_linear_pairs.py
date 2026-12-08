"""Alternate warmed linear DFlash2 and resident DDTree on identical prompts."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
p=argparse.ArgumentParser(description=__doc__)
for name in ('tree_binary','linear_binary','target','draft','config','prompts','output'):p.add_argument(name,type=Path)
p.add_argument('--resume',action='store_true')
a=p.parse_args()
if not a.output.is_dir():p.error('output directory must already exist')
prompts=json.loads(a.prompts.read_text())['prompts']
for index,(name,prompt) in enumerate(prompts.items(),1):
 for trial in range(3):
  for mode in (('linear','tree') if trial%2==0 else ('tree','linear')):
   for attempt in range(8):
    stem=a.output/f'{index}-{trial}-{mode}-{attempt}';manifest=stem.with_suffix('.json');log=stem.with_suffix('.log')
    if manifest.exists() or log.exists():
     if not a.resume:raise FileExistsError(stem)
     if manifest.exists() and log.exists() and json.loads(manifest.read_text()).get('returncode')==0:
      print(name,trial,mode,'previous PASS',flush=True);break
     continue
    if mode=='linear':
     cmd=[sys.executable,'-B','benchmarks/fixes/f023c_run.py',str(a.linear_binary),str(a.target),str(a.draft),str(a.config),str(manifest),'128',*map(str,prompt['input_ids']),'--timeout','1800','--resident-head','--resident-draft-head','--warmup']
    else:
     cmd=[sys.executable,'-B','benchmarks/fixes/f023d9d_generation_run.py',str(a.tree_binary),str(a.target),str(a.draft),str(a.config),str(manifest),'--mode','b5','--prefix',str(index),'--resident-draft-head','--timeout','1800']
    with log.open('x') as out:r=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
    if r.returncode==0:
     print(name,trial,mode,'PASS',flush=True);break
    if 'nonzero GPU utilization before launch' not in log.read_text():raise SystemExit(f'failed: {log}')
    time.sleep(8)
   else:raise SystemExit(f'GPU guard refused {name} {trial} {mode}')
