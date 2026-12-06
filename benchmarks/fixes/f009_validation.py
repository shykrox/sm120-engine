"""Run one pack-backed F009 regression with the shared production GPU guard."""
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
    p.add_argument('--quick', action='store_true')
    p.add_argument('--memcheck', action='store_true')
    p.add_argument('--test-arg', action='append', default=[], help='append an argument after the pack path')
    p.add_argument('--timeout', type=int, default=1200)
    a = p.parse_args()
    binary, pack = a.binary.resolve(strict=True), a.pack.resolve(strict=True)
    if a.manifest.exists() or a.timeout <= 0:
        p.error('manifest must be new and timeout positive')
    name = 'f009-validation-' + uuid4().hex[:8]
    command = [
        'podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never',
        '--read-only', '--cap-drop=ALL', '--device', 'nvidia.com/gpu=all',
        '-v', f'{binary.parent}:/binary:ro,z', '-v', f'{pack.parent}:/models:ro,z',
    ]
    if a.memcheck:
        command += ['--entrypoint', '/usr/local/cuda/bin/compute-sanitizer', guard.IMAGE,
                    '--tool', 'memcheck', '--report-api-errors', 'no', '--error-exitcode', '42',
                    f'/binary/{binary.name}']
    else:
        command += ['--entrypoint', f'/binary/{binary.name}', guard.IMAGE]
    command += [f'/models/{pack.name}']
    command += a.test_arg
    if a.quick:
        command.append('--quick')
    return run_guarded(command, name, a.manifest.resolve(), timeout_seconds=a.timeout)


if __name__ == '__main__':
    sys.exit(main())
