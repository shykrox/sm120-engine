"""Run three warmed alternating host/device DDTree pairs per historical prompt."""
import argparse
from pathlib import Path
import subprocess,sys
p=argparse.ArgumentParser(description=__doc__)
for name in ('binary','target','draft','config','output'):p.add_argument(name,type=Path)
p.add_argument('--pairs',type=int,default=3)
a=p.parse_args()
if a.pairs<1 or not a.output.is_dir():p.error('invalid pair count or output directory')
runner=Path(__file__).with_name('f023d9a_run.py')
for prompt in range(1,5):
 for pair in range(a.pairs):
  order=('host','device') if pair%2==0 else ('device','host')
  for mode in order:
   stem=a.output/f'prompt-{prompt}-pair-{pair}-{mode}'
   manifest=stem.with_suffix('.json');log=stem.with_suffix('.log')
   if manifest.exists() or log.exists():raise FileExistsError(stem)
   cmd=[sys.executable,'-B',str(runner),str(a.binary),str(a.target),str(a.draft),str(a.config),str(manifest),'--prefix',str(prompt),'--resident-draft-head','--timeout','1800']
   if mode=='host':cmd.append('--host-root')
   with log.open('x') as out:subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
   print(prompt,pair,mode,'PASS',flush=True)
