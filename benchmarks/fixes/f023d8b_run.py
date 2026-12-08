"""Run experimental Qwen4 DFlash2 generation with the shared GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission-06'))
from run_sglang import guard,run_guarded
p=argparse.ArgumentParser(description=__doc__)
for name in ('binary','target','draft_pack','config','manifest'): p.add_argument(name,type=Path)
p.add_argument('count',type=int); p.add_argument('ids',type=int,nargs='+');p.add_argument('--timeout',type=int,default=1200)
p.add_argument('--resident-head',action='store_true')
p.add_argument('--resident-draft-head',action='store_true')
p.add_argument('--warmup',action='store_true')
a=p.parse_args()
if a.timeout<=0 or a.count<=0 or a.manifest.exists(): p.error('invalid timeout/count or manifest exists')
binary,target,draft,config=(x.resolve(strict=True) for x in (a.binary,a.target,a.draft_pack,a.config))
name='f023d8b-'+uuid4().hex[:8]
cmd=['podman','run','--rm','--name',name,'--network=none','--pull=never','--read-only','--cap-drop=ALL',
     '--device','nvidia.com/gpu=all','-v',f'{binary.parent}:/binary:ro,z',
     '-v',f'{target.parent}:/target:ro,z','-v',f'{draft.parent}:/draft:ro,z',
     '-v',f'{config.parent}:/config:ro,z','--entrypoint',f'/binary/{binary.name}',guard.IMAGE,
     'generate-f023d8b-ddtree',f'/target/{target.name}',f'/draft/{draft.name}',f'/config/{config.name}',str(a.count),*map(str,a.ids)]
if a.resident_head: cmd[2:2]=['--env','SM120_F023C2_RESIDENT_HEAD=1']
if a.resident_draft_head: cmd[2:2]=['--env','SM120_F023C3_DRAFT_HEAD=1']
if a.warmup: cmd[2:2]=['--env','SM120_F023C3_WARMUP=1']
raise SystemExit(run_guarded(cmd,name,a.manifest.resolve(),timeout_seconds=a.timeout))
