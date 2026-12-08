"""Three alternated warmed runs for each historical prompt; uses the shared GPU guard."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

p = argparse.ArgumentParser(description=__doc__)
for name in ('binary', 'target', 'draft', 'config', 'output'):
    p.add_argument(name, type=Path)
p.add_argument('--resume', action='store_true')
a = p.parse_args()
if not a.output.is_dir():
    p.error('output directory must already exist')
runners = {'base': Path(__file__).with_name('f023d9b5_generation_run.py'),
           'resident': Path(__file__).with_name('f023d9c_generation_run.py')}
for prompt in range(1, 5):
    for trial in range(3):
        order = ('base', 'resident') if trial % 2 == 0 else ('resident', 'base')
        for mode in order:
            base = f'prompt-{prompt}-trial-{trial}-{mode}'
            for attempt in range(8):
                stem = a.output / (base + (f'-retry{attempt}' if attempt else ''))
                manifest, log = stem.with_suffix('.json'), stem.with_suffix('.log')
                if manifest.exists() or log.exists():
                    if not a.resume:
                        raise FileExistsError(stem)
                    if manifest.exists() and log.exists() and json.loads(manifest.read_text()).get('returncode') == 0 and 'PASS' in log.read_text():
                        print(prompt, trial, mode, 'previous PASS', flush=True)
                        break
                    continue
                cmd = [sys.executable, '-B', str(runners[mode]), str(a.binary), str(a.target), str(a.draft),
                       str(a.config), str(manifest), '--mode', 'b5', '--prefix', str(prompt),
                       '--resident-draft-head', '--timeout', '1800']
                with log.open('x') as out:
                    result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
                if result.returncode == 0 and 'PASS' in log.read_text():
                    print(prompt, trial, mode, 'PASS', flush=True)
                    break
                if 'nonzero GPU utilization before launch' not in log.read_text():
                    raise RuntimeError(f'run failed: {log}')
                time.sleep(8)
            else:
                raise RuntimeError(f'GPU guard refused {base}')
