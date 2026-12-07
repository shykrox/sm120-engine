"""Run guarded, alternating Qwen4 prefill pairs with explicit chunk sizes."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'benchmarks/mission-12/run_profile.py'
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline', type=Path)
p.add_argument('candidate', type=Path)
p.add_argument('pack', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--contexts', default='512,4096,8192')
p.add_argument('--candidate-chunk', type=int, default=32)
p.add_argument('--baseline-chunk', type=int, default=1)
p.add_argument('--tokens', type=int, default=32)
p.add_argument('--repetitions', type=int, default=3)
p.add_argument('--timeout', type=int, default=400)
a = p.parse_args()
if not 1 <= a.baseline_chunk <= 64 or not 1 <= a.candidate_chunk <= 64 or a.repetitions < 1 or a.timeout < 1:
    p.error('invalid chunk, repetitions or timeout')
for path in (a.baseline, a.candidate, a.pack): path.resolve(strict=True)
a.output.mkdir(parents=True, exist_ok=False)
for context in map(int, a.contexts.split(',')):
    if context < 1: p.error('invalid context')
    for iteration in range(1, a.repetitions + 1):
        entries = [('baseline', a.baseline, a.baseline_chunk), ('device', a.candidate, a.candidate_chunk)]
        if iteration % 2 == 0: entries.reverse()
        for label, binary, chunk in entries:
            name = f'{label}-{context}-{iteration}'
            cmd = [sys.executable, '-B', str(RUNNER), str(binary.resolve()), str(a.pack.resolve()),
                   str((a.output / name).resolve()), '--mode', 'generate-f009-head', '--context', str(context),
                   '--prefill-chunk', str(chunk), '--tokens', str(a.tokens), '--timeout', str(a.timeout)]
            for attempt in range(10):
                out, err = a.output / (name + '.json'), a.output / (name + '.stderr')
                with out.open('x') as stdout, err.open('x') as stderr:
                    result = subprocess.run(cmd, stdout=stdout, stderr=stderr, check=False)
                if not result.returncode: break
                if 'nonzero GPU utilization before launch' not in err.read_text() or attempt == 9:
                    raise SystemExit(f'{name} failed: exit {result.returncode}; evidence retained')
                stem = a.output / f'{name}-idle-retry-{attempt + 1}'
                out.rename(stem.with_suffix('.json')); err.rename(stem.with_suffix('.stderr'))
                (a.output / name).rename(stem); time.sleep(2)
print(f'Paired results retained in {a.output}')
