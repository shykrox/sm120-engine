"""Run the Qwen4/DFlash2 integration under the shared production GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission-06'))
from run_sglang import guard,run_guarded
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('binary',type=Path); p.add_argument('target',type=Path); p.add_argument('draft_pack',type=Path)
p.add_argument('config',type=Path); p.add_argument('manifest',type=Path)
p.add_argument('--mode',choices=('b9b','b4','b5'),required=True)
p.add_argument('--prefix',type=int); p.add_argument('--oracle-dump',action='store_true'); p.add_argument('--reverse',action='store_true'); p.add_argument('--memcheck',action='store_true'); p.add_argument('--timeout',type=int,default=1200)
p.add_argument('--ids',type=int,nargs='+',help='append explicit input token IDs for compatible capture binaries')
p.add_argument('--resident-draft-head',action='store_true'); p.add_argument('--host-root',action='store_true')
p.add_argument('--diagnostic',action='store_true')
a=p.parse_args()
if a.timeout<=0 or a.manifest.exists(): p.error('invalid timeout or manifest exists')
binary,target,draft,config=(x.resolve(strict=True) for x in (a.binary,a.target,a.draft_pack,a.config))
name='f023d9a-'+uuid4().hex[:8]
cmd=['podman','run','--rm','--name',name,'--network=none','--pull=never','--read-only','--cap-drop=ALL',
     '--device','nvidia.com/gpu=all','-v',f'{binary.parent}:/binary:ro,z',
     '-v',f'{target.parent}:/target:ro,z','-v',f'{draft.parent}:/draft:ro,z',
     '-v',f'{config.parent}:/config:ro,z']
if a.mode != 'b9b': cmd += ['--env','SM120_F023D9B4_OWNED=1']
if a.mode == 'b5': cmd += ['--env','SM120_F023D9B5_SCRATCH=1','--env','SM120_F023D9B5_POOL=1']
cmd += ['--env','SM120_F023D9C_GDN=1','--env','SM120_F023D9C_QSA=1','--env','SM120_F023D9C_CHAIN=1']
cmd += ['--env','SM120_F023D9D_GPU_MERGE=1','--env','SM120_F023D9D_RESIDENT_HEAD=1']
if a.diagnostic: cmd += ['--env','SM120_F023D9D_DIAGNOSTIC=1']
if a.resident_draft_head: cmd += ['--env','SM120_F023C3_DRAFT_HEAD=1']
if a.host_root: cmd += ['--env','SM120_F023D9B_HOST_QSA=1']
if a.memcheck:
    cmd+=['--entrypoint','/usr/local/cuda/bin/compute-sanitizer',guard.IMAGE,'--tool','memcheck',
          '--report-api-errors','no','--error-exitcode','42',f'/binary/{binary.name}']
else: cmd+=['--entrypoint',f'/binary/{binary.name}',guard.IMAGE]
cmd += [f'/target/{target.name}',f'/draft/{draft.name}',f'/config/{config.name}']
if a.prefix is not None: cmd.append(str(a.prefix))
if a.oracle_dump:
    if a.prefix is None: p.error('--oracle-dump requires --prefix')
    cmd.append('--oracle-dump')
if a.reverse:
    if a.prefix is None: p.error('--reverse requires --prefix')
    cmd.append('--reverse')
if a.ids is not None:
    if a.prefix is None or not a.oracle_dump or len(a.ids)!=a.prefix: p.error('--ids requires --oracle-dump and one ID per prefix position')
    cmd.extend(map(str,a.ids))
raise SystemExit(run_guarded(cmd,name,a.manifest.resolve(),timeout_seconds=a.timeout))
