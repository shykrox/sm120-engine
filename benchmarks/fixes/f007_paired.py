"""Run alternating guarded F006/F007 Qwen4 measurements without overwriting evidence."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'benchmarks/mission-12/run_profile.py'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('pack', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--mode', default='generate-f007-device')
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--timeout', type=int, default=1200)
    args = p.parse_args()
    if args.repetitions < 1:
        p.error('repetitions must be positive')
    for path in (args.baseline, args.candidate, args.pack):
        path.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for context, length, chunk in (('short', 10, 1), ('4096', 4096, 32)):
        for iteration in range(1, args.repetitions + 1):
            # Alternate order as well as pairing, mitigating time drift.
            entries = [('baseline', args.baseline, 'generate-f006-device'),
                       ('device', args.candidate, args.mode)]
            if iteration % 2 == 0:
                entries.reverse()
            for label, binary, mode in entries:
                name = f'{label}-{context}-{iteration}'
                cmd = [sys.executable, '-B', str(RUNNER), str(binary.resolve()), str(args.pack.resolve()),
                       str(out / name), '--mode', mode, '--context', str(length), '--prefill-chunk', str(chunk),
                       '--tokens', '8', '--timeout', str(args.timeout)]
                with (out / (name + '.json')).open('x') as stdout, (out / (name + '.stderr')).open('x') as stderr:
                    result = subprocess.run(cmd, stdout=stdout, stderr=stderr, check=False)
                if result.returncode:
                    raise SystemExit(f'{name} failed: exit {result.returncode}; evidence retained in {out}')
    print(f'Paired results retained in {out}')


if __name__ == '__main__':
    main()
