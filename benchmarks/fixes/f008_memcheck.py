"""Run an F008 kernel test under Compute Sanitizer and the shared GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mission-06'))
from run_sglang import guard, run_guarded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('--pack', type=Path)
    p.add_argument('--timeout', type=int, default=600)
    a = p.parse_args()
    binary = a.binary.resolve(strict=True)
    if a.manifest.exists() or a.timeout <= 0:
        p.error('manifest must be new and timeout positive')
    pack = a.pack.resolve(strict=True) if a.pack else None
    name = 'f008-memcheck-' + uuid4().hex[:8]
    cmd = ['podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never',
           '--read-only', '--cap-drop=ALL', '--device', 'nvidia.com/gpu=all',
           '-v', f'{binary.parent}:/binary:ro,z',
           *(['-v', f'{pack.parent}:/models:ro,z'] if pack else []),
           '--entrypoint', '/usr/local/cuda/bin/compute-sanitizer', guard.IMAGE,
           '--tool', 'memcheck', '--error-exitcode', '42', f'/binary/{binary.name}',
           *([f'/models/{pack.name}'] if pack else [])]
    return run_guarded(cmd, name, a.manifest.resolve(), timeout_seconds=a.timeout)


if __name__ == '__main__':
    sys.exit(main())
