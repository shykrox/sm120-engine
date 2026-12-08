"""Run three alternated, prewarmed comparisons of the three QSA variants."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
p=argparse.ArgumentParser(description=__doc__)
for name in ('binary','target','draft','config','output'): p.add_argument(name,type=Path)
p.add_argument('--resume',action='store_true')
a=p.parse_args()
if not a.output.is_dir(): p.error('output directory must already exist')
runner=Path(__file__).with_name('f023d9b5_generation_run.py')
for prompt in range(1,5):
 for trial in range(3):
  order=('b9b','b4','b5') if trial%2==0 else ('b5','b4','b9b')
  for mode in order:
   base=f'prompt-{prompt}-trial-{trial}-{mode}'
   attempt=0
   while True:
    stem=a.output/(base+(f'-retry{attempt}' if attempt else ''))
    manifest=stem.with_suffix('.json');log=stem.with_suffix('.log')
    if not manifest.exists() and not log.exists(): break
    if not a.resume: raise FileExistsError(stem)
    if manifest.exists() and log.exists() and json.loads(manifest.read_text()).get('returncode')==0 and 'PASS' in log.read_text():
     print(prompt,trial,mode,'previous PASS',flush=True);break
    attempt+=1
   if manifest.exists(): continue
   cmd=[sys.executable,'-B',str(runner),str(a.binary),str(a.target),str(a.draft),str(a.config),str(manifest),'--mode',mode,'--prefix',str(prompt),'--resident-draft-head','--timeout','1800']
   with log.open('x') as out: subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
   print(prompt,trial,mode,'PASS',flush=True)
