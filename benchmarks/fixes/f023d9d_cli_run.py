"""Run the actual DDTree CLI with the shared GPU guard and no network."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission-06'))
from run_sglang import guard,run_guarded
p=argparse.ArgumentParser(description=__doc__)
for name in ('binary','target','draft','config','manifest'): p.add_argument(name,type=Path)
p.add_argument('--count',type=int,default=16)
p.add_argument('--ids',type=int,nargs='+',default=[78768])
p.add_argument('--greedy',action='store_true',help='run the resident F009 greedy reference')
p.add_argument('--timeout',type=int,default=1200)
a=p.parse_args()
if a.count<=0 or a.timeout<=0 or a.manifest.exists():p.error('invalid output or limits')
binary,target,draft,config=(x.resolve(strict=True) for x in (a.binary,a.target,a.draft,a.config))
name='f023d9d-cli-'+uuid4().hex[:8]
cmd=['podman','run','--rm','--name',name,'--network=none','--pull=never','--read-only','--cap-drop=ALL','--device','nvidia.com/gpu=all',
     '-v',f'{binary.parent}:/binary:ro,z','-v',f'{target.parent}:/target:ro,z','-v',f'{draft.parent}:/draft:ro,z','-v',f'{config.parent}:/config:ro,z']
for key in ('SM120_F023D9B4_OWNED','SM120_F023D9B5_SCRATCH','SM120_F023D9B5_POOL','SM120_F023D9C_GDN','SM120_F023D9C_QSA','SM120_F023D9C_CHAIN','SM120_F023C2_RESIDENT_HEAD','SM120_F023C3_DRAFT_HEAD','SM120_F023D9D_RESIDENT_HEAD'):
    cmd+=['--env',key+'=1']
cmd+=['--entrypoint',f'/binary/{binary.name}',guard.IMAGE]
if a.greedy: cmd+=['generate-f009-head',f'/target/{target.name}',str(a.count),*map(str,a.ids)]
else: cmd+=['generate-f023d8b-ddtree',f'/target/{target.name}',f'/draft/{draft.name}',f'/config/{config.name}',str(a.count),*map(str,a.ids)]
raise SystemExit(run_guarded(cmd,name,a.manifest.resolve(),timeout_seconds=a.timeout))
