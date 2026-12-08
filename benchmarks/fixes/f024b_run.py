"""Run one guarded, pack-backed F024B or historical greedy comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks/mission-06'))
from run_sglang import guard, run_guarded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('pack', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('--context', type=int, required=True)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--tp2', action='store_true')
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--profile-output', type=Path, help='new directory for an instrumented Nsight Systems trace')
    a = p.parse_args()
    if a.context <= 0 or a.tokens <= 0 or a.manifest.exists() or a.timeout <= 0:
        p.error('positive dimensions and a new manifest are required')
    binary, pack = a.binary.resolve(strict=True), a.pack.resolve(strict=True)
    pattern = (2229, 5631, 1725, 13)
    ids = [str(pattern[i % len(pattern)]) for i in range(a.context)]
    name = 'f024b-greedy-' + uuid4().hex[:8]
    profile_mount, entry, prefix = [], f'/binary/{binary.name}', []
    if a.profile_output:
        if a.profile_output.exists(): p.error('profile output must be new')
        a.profile_output.mkdir(parents=True, mode=0o700)
        profile_mount = ['-v', f'{a.profile_output.resolve()}:/profile:rw,z']
        entry = '/opt/nvidia/nsight-compute/2026.4.0/host/target-linux-x64/nsys'
        prefix = ['profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none', '--export=sqlite',
                  '--stats=false', '--output=/profile/trace', f'/binary/{binary.name}']
    command = ['podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never',
               '--read-only', '--cap-drop=ALL', '--device', 'nvidia.com/gpu=all',
               '-v', f'{binary.parent}:/binary:ro,z', '-v', f'{pack.parent}:/models:ro,z', *profile_mount,
               *(['-e', 'SM120_F024B_GDN_TP2=1'] if a.tp2 else []),
               '--entrypoint', entry, guard.IMAGE, *prefix,
               'generate-f009-head', f'/models/{pack.name}', str(a.tokens), *ids]
    rc = run_guarded(command, name, a.manifest.resolve(), timeout_seconds=a.timeout)
    result = json.loads(a.manifest.read_text())
    result['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    result['tp2'] = a.tp2
    a.manifest.write_text(json.dumps(result, indent=2) + '\n')
    return rc

if __name__ == '__main__':
    raise SystemExit(main())
