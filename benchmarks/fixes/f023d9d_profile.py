"""Profile one warmed F023D9A tree forward under the shared GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mission-06'))
from run_sglang import guard,run_guarded
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('binary',type=Path);p.add_argument('target',type=Path);p.add_argument('output',type=Path)
p.add_argument('--mode',choices=('b9b','b4','b5'),required=True);p.add_argument('--timeout',type=int,default=1200)
a=p.parse_args();binary=a.binary.resolve(strict=True);target=a.target.resolve(strict=True)
if a.output.exists() or a.timeout<=0:p.error('output exists or timeout invalid')
a.output.mkdir(parents=True,mode=0o700);out=a.output.resolve();name='f023d9b5-profile-'+uuid4().hex[:8]
cmd=['podman','run','--rm','--name',name,'--network=none','--pull=never','--read-only','--cap-drop=ALL','--device','nvidia.com/gpu=all',
     '-v',f'{binary.parent}:/binary:ro,z','-v',f'{target.parent}:/target:ro,z','-v',f'{out}:/results:rw,z']
if a.mode != 'b9b':cmd+=['--env','SM120_F023D9B4_OWNED=1']
if a.mode == 'b5':cmd+=['--env','SM120_F023D9B5_SCRATCH=1','--env','SM120_F023D9B5_POOL=1']
if a.mode == 'b5':cmd+=['--env','SM120_F023D9C_GDN=1','--env','SM120_F023D9C_QSA=1','--env','SM120_F023D9C_CHAIN=1']
cmd+=['--env','SM120_F023D9C_P2P_STATS=1','--env','SM120_F023D9D_RESIDENT_HEAD=1']
cmd+=['--entrypoint','/opt/nvidia/nsight-compute/2026.4.0/host/target-linux-x64/nsys',guard.IMAGE,'profile','--trace=cuda',
      '--sample=none','--cpuctxsw=none','--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=stop',
      '--export=sqlite','--stats=false','--output=/results/trace',f'/binary/{binary.name}',f'/target/{target.name}']
raise SystemExit(run_guarded(cmd,name,out/'manifest.json',timeout_seconds=a.timeout))
