"""Capture target activations and compare the real Basalt draft at identical prefix KV."""
import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for n in ('capture','basalt','target','draft','config','prompts','task','output'):p.add_argument(n,type=Path)
p.add_argument('--names',nargs='+',default=['code','conversation','reasoning','json'])
p.add_argument('--native-kv',action='store_true',help='rebuild KV from the same captured taps instead of imposing SM120 KV')
a=p.parse_args(); prompts=json.loads(a.prompts.read_text())['prompts'];a.task=a.task.resolve(strict=True);a.output=a.output.resolve(strict=True)
runner=Path(__file__).with_name('f023b_run.py');baseline=Path(__file__).with_name('f023c1b-basalt.py')
for name in a.names:
 tag=name+('-native' if a.native_kv else '')
 ids=prompts[name]['input_ids']; trace=a.output/f'{tag}-capture.log'; manifest=a.output/f'{tag}-capture.manifest.json'; fixture=a.task/f'{tag}-fixture'; out=a.task/f'{tag}-basalt'; run=a.task/f'{tag}-basalt-run.json'; result=a.task/f'{tag}-comparison.json'
 cmd=[sys.executable,'-B',str(runner),str(a.capture),str(a.target),str(a.draft),str(a.config),str(manifest),'--prefix',str(len(ids)),'--oracle-dump','--ids',*map(str,ids),'--timeout','1200']
 with trace.open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 subprocess.run([sys.executable,'-B',str(baseline),'prepare',str(trace),str(fixture),*([] if a.native_kv else ['--force-kv'])],check=True)
 subprocess.run([sys.executable,'-B',str(baseline),'run',str(a.basalt),str(a.draft),str(fixture),str(out),str(run),'--timeout','1200'],check=True)
 subprocess.run([sys.executable,'-B',str(baseline),'compare',str(trace),str(out),str(result)],check=True)
 print('NATURAL COMPLETE',name,flush=True)
