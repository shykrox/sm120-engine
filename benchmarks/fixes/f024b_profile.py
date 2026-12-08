"""Capture a targeted Nsight Systems trace of the matched real-weight GDN test."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks/mission-06'))
from run_sglang import guard, run_guarded
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('binary', type=Path); p.add_argument('pack', type=Path); p.add_argument('output', type=Path)
a = p.parse_args(); binary = a.binary.resolve(strict=True); pack = a.pack.resolve(strict=True)
if a.output.exists(): p.error('output already exists')
a.output.mkdir(parents=True, mode=0o700); out = a.output.resolve(); name = 'f024b-profile-' + uuid4().hex[:8]
cmd = ['podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never', '--read-only', '--cap-drop=ALL',
       '--device', 'nvidia.com/gpu=all', '-v', f'{binary.parent}:/binary:ro,z', '-v', f'{pack.parent}:/models:ro,z',
       '-v', f'{out}:/results:rw,z', '--entrypoint', '/opt/nvidia/nsight-compute/2026.4.0/host/target-linux-x64/nsys',
       guard.IMAGE, 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none', '--export=sqlite', '--stats=false',
       '--output=/results/trace', f'/binary/{binary.name}', f'/models/{pack.name}', '/binary/activation-position9.txt', 'bench']
raise SystemExit(run_guarded(cmd, name, out / 'manifest.json', timeout_seconds=1200))
