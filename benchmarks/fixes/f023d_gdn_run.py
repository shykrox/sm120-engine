"""Run an isolated F023D tree primitive under the shared GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission-06'))
from run_sglang import guard,run_guarded

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('binary',type=Path)
p.add_argument('manifest',type=Path)
p.add_argument('--memcheck',action='store_true')
p.add_argument('--timeout',type=int,default=1200)
a=p.parse_args()
binary=a.binary.resolve(strict=True)
if a.manifest.exists() or a.timeout<=0: p.error('invalid manifest or timeout')
name='f023d-tree-'+uuid4().hex[:8]
cmd=['podman','run','--rm','--name',name,'--network=none','--pull=never','--read-only',
     '--cap-drop=ALL','--device','nvidia.com/gpu=all','-v',f'{binary.parent}:/binary:ro,z']
if a.memcheck:
    cmd+=['--entrypoint','/usr/local/cuda/bin/compute-sanitizer',guard.IMAGE,'--tool','memcheck',
          '--report-api-errors','no','--error-exitcode','42',f'/binary/{binary.name}']
else:
    cmd+=['--entrypoint',f'/binary/{binary.name}',guard.IMAGE]
raise SystemExit(run_guarded(cmd,name,a.manifest.resolve(),timeout_seconds=a.timeout))
