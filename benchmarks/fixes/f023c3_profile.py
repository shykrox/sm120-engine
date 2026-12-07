"""Capture a warmed F023C3 CUDA timeline under the GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mission-06'))
from run_sglang import guard, run_guarded

p = argparse.ArgumentParser(description=__doc__)
for name in ('binary', 'target', 'draft', 'config', 'output'):
    p.add_argument(name, type=Path)
p.add_argument('--resident-draft-head', action='store_true')
p.add_argument('--timeout', type=int, default=1200)
a = p.parse_args()
binary, target, draft, config = (x.resolve(strict=True) for x in (a.binary, a.target, a.draft, a.config))
if a.output.exists() or a.timeout <= 0:
    p.error('output already exists or timeout invalid')
a.output.mkdir(parents=True)
name = 'f023c3-profile-' + uuid4().hex[:8]
cmd = ['podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never', '--read-only',
       '--cap-drop=ALL', '--device', 'nvidia.com/gpu=all',
       '-v', f'{binary.parent}:/binary:ro,z', '-v', f'{target.parent}:/target:ro,z',
       '-v', f'{draft.parent}:/draft:ro,z', '-v', f'{config.parent}:/config:ro,z',
       '-v', f'{a.output.resolve()}:/results:rw,z']
cmd += ['--env', 'SM120_F023C2_RESIDENT_HEAD=1', '--env', 'SM120_F023C3_WARMUP=1']
if a.resident_draft_head:
    cmd += ['--env', 'SM120_F023C3_DRAFT_HEAD=1']
cmd += ['--entrypoint', '/opt/nvidia/nsight-compute/2026.4.0/host/target-linux-x64/nsys',
        guard.IMAGE, 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none', '--cuda-graph-trace=node',
        '--export=sqlite', '--stats=false', '--output=/results/trace',
        f'/binary/{binary.name}', 'generate-f023c-dflash2', f'/target/{target.name}',
        f'/draft/{draft.name}', f'/config/{config.name}', '16', '78768']
raise SystemExit(run_guarded(cmd, name, (a.output / 'manifest.json').resolve(), timeout_seconds=a.timeout))
