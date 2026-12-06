"""Run alternating guarded F009/F011 Qwen4 measurements without overwriting evidence."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'benchmarks/mission-12/run_profile.py'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('pack', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--mode', default='generate-f007-device')
    p.add_argument('--baseline-mode', default='generate-f009-head')
    p.add_argument('--tokens', type=int, default=16)
    p.add_argument('--contexts', default='10,4096,8192')
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--timeout', type=int, default=1200)
    args = p.parse_args()
    if args.repetitions < 1:
        p.error('repetitions must be positive')
    for path in (args.baseline, args.candidate, args.pack):
        path.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for length in (int(value) for value in args.contexts.split(',')):
        context, chunk = ('short' if length == 10 else str(length)), (1 if length == 10 else 32)
        for iteration in range(1, args.repetitions + 1):
            # Alternate order as well as pairing, mitigating time drift.
            entries = [('baseline', args.baseline, args.baseline_mode),
                       ('device', args.candidate, args.mode)]
            if iteration % 2 == 0:
                entries.reverse()
            for label, binary, mode in entries:
                name = f'{label}-{context}-{iteration}'
                cmd = [sys.executable, '-B', str(RUNNER), str(binary.resolve()), str(args.pack.resolve()),
                       str(out / name), '--mode', mode, '--context', str(length), '--prefill-chunk', str(chunk),
                       '--tokens', str(args.tokens), '--timeout', str(args.timeout)]
                for attempt in range(10):
                    result_json = out / (name + '.json')
                    result_stderr = out / (name + '.stderr')
                    with result_json.open('x') as stdout, result_stderr.open('x') as stderr:
                        result = subprocess.run(cmd, stdout=stdout, stderr=stderr, check=False)
                    if not result.returncode:
                        break
                    # Preserve failed guard evidence and only retry the transient idle preflight.
                    if 'nonzero GPU utilization before launch' not in result_stderr.read_text() or attempt == 9:
                        raise SystemExit(f'{name} failed: exit {result.returncode}; evidence retained in {out}')
                    stem = out / f'{name}-idle-retry-{attempt + 1}'
                    result_json.rename(stem.with_suffix('.json'))
                    result_stderr.rename(stem.with_suffix('.stderr'))
                    (out / name).rename(stem)
                    time.sleep(2)
    print(f'Paired results retained in {out}')


if __name__ == '__main__':
    main()
