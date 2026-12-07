"""Run paired F023C/F023C1 natural-prompt samples, serialized with the GPU guard."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('target',type=Path)
p.add_argument('draft',type=Path);p.add_argument('config',type=Path);p.add_argument('prompts',type=Path)
p.add_argument('output_dir',type=Path);p.add_argument('--count',type=int,default=128)
a=p.parse_args(); prompts=json.loads(a.prompts.read_text())
if a.count<1 or not a.output_dir.is_dir(): p.error('invalid output or count')
runner=Path(__file__).with_name('f023c_run.py')
for index,(name,prompt) in enumerate(prompts.items()):
    sequence=[('before',a.old),('after',a.new)]
    if index%2: sequence.reverse()
    for variant,binary in sequence:
        stem=a.output_dir/(name+'-'+variant)
        manifest=stem.with_suffix('.manifest.json'); log=stem.with_suffix('.log')
        if manifest.exists() or log.exists(): raise FileExistsError(stem)
        cmd=[sys.executable,'-B',str(runner),str(binary),str(a.target),str(a.draft),str(a.config),str(manifest),str(a.count),*map(str,prompt['ids']),'--timeout','1800']
        with log.open('x') as out: subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
        result=json.loads(log.read_text()); print(name,variant,len(result['generated_ids']),result['accepted'],result['proposed'],flush=True)
