"""Measure resident greedy with 16 initial decode steps excluded as warmup."""
import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for name in ('binary','target','draft','config','prompts','output'):p.add_argument(name,type=Path)
p.add_argument('--resume',action='store_true');a=p.parse_args()
if not a.output.is_dir():p.error('output directory must already exist')
for index,(name,prompt) in enumerate(json.loads(a.prompts.read_text())['prompts'].items(),1):
 for trial in range(3):
  for attempt in range(8):
   stem=a.output/f'{index}-{trial}-{attempt}';manifest=stem.with_suffix('.json');log=stem.with_suffix('.log')
   if manifest.exists() or log.exists():
    if not a.resume:raise FileExistsError(stem)
    if manifest.exists() and log.exists() and json.loads(manifest.read_text()).get('returncode')==0:
     print(name,trial,'previous PASS',flush=True);break
    continue
   cmd=[sys.executable,'-B','benchmarks/fixes/f023d9d_cli_run.py',str(a.binary),str(a.target),str(a.draft),str(a.config),str(manifest),'--count','128','--greedy','--timeout','1800','--ids',*map(str,prompt['input_ids'])]
   with log.open('x') as out:r=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
   if r.returncode==0:print(name,trial,'PASS',flush=True);break
   if 'nonzero GPU utilization before launch' not in log.read_text():raise SystemExit(f'failed: {log}')
   time.sleep(8)
  else:raise SystemExit(f'GPU guard refused {name} {trial}')
