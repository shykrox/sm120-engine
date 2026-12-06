"""Capture selected F007 kernels with Nsight Compute under the shared GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mission-06'))
from run_sglang import guard, run_guarded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('pack', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('--kernel', default='q8_rows')
    p.add_argument('--timeout', type=int, default=600)
    args = p.parse_args()
    binary = args.binary.resolve(strict=True)
    pack = args.pack.resolve(strict=True)
    if args.manifest.exists() or args.timeout <= 0:
        p.error('manifest must be new and timeout positive')
    name = 'f008-ncu-' + uuid4().hex[:8]
    cmd = ['podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never',
           '--read-only', '--cap-drop=ALL', '--device', 'nvidia.com/gpu=all',
           '-v', f'{binary.parent}:/binary:ro,z', '-v', f'{pack.parent}:/models:ro,z',
           '--entrypoint', '/usr/local/cuda/bin/ncu', guard.IMAGE, '--csv', '--set', 'basic',
           '--kernel-name-base', 'function', '--kernel-name', 'regex:' + args.kernel,
           '--launch-count', '1', f'/binary/{binary.name}', 'generate-f007-device',
           f'/models/{pack.name}', '1', '2229']
    return run_guarded(cmd, name, args.manifest.resolve(), timeout_seconds=args.timeout)


if __name__ == '__main__':
    sys.exit(main())
