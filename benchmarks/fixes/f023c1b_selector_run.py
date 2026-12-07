"""Run the real-Basalt/SM120 conditional-selector witness under the shared GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission-06'))
from run_sglang import guard,run_guarded
p=argparse.ArgumentParser(description=__doc__)
for n in ('binary','draft','trace','logits','manifest'):p.add_argument(n,type=Path)
p.add_argument('--anchor',type=int,required=True);p.add_argument('--timeout',type=int,default=1200)
a=p.parse_args(); binary,draft,trace,logits=(x.resolve(strict=True) for x in (a.binary,a.draft,a.trace,a.logits))
if a.manifest.exists() or a.timeout<=0 or a.anchor<0:p.error('invalid manifest, timeout or anchor')
name='f023c1b-selector-'+uuid4().hex[:8]
cmd=['podman','run','--rm','--name',name,'--network=none','--pull=never','--read-only','--cap-drop=ALL','--security-opt=label=disable','--device','nvidia.com/gpu=all','-v',f'{binary}:/binary:ro','-v',f'{draft}:/draft:ro','-v',f'{trace}:/trace:ro','-v',f'{logits}:/logits:ro','--entrypoint','/binary',guard.IMAGE,'/draft','/trace','/logits',str(a.anchor)]
raise SystemExit(run_guarded(cmd,name,a.manifest.resolve(),timeout_seconds=a.timeout))
