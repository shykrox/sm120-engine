"""Alternating, warmed F023C3 generation pairs on the four F023C1 prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
for name in ('binary', 'target', 'draft', 'config', 'prompts', 'output'):
    p.add_argument(name, type=Path)
p.add_argument('--count', type=int, default=128)
p.add_argument('--repetitions', type=int, default=3)
p.add_argument('--resume', action='store_true', help='reuse completed pairs and preserve failed attempts')
a = p.parse_args()
if a.count < 1 or a.repetitions < 1 or (a.output.exists() and not a.resume):
    p.error('invalid count or output exists without --resume')
a.output.mkdir(parents=True, exist_ok=a.resume)
run_info = {'binary_sha256': hashlib.file_digest(a.binary.open('rb'), 'sha256').hexdigest(),
            'binary': str(a.binary.resolve()), 'target': str(a.target.resolve()),
            'draft': str(a.draft.resolve()), 'config': str(a.config.resolve()),
            'prompts_sha256': hashlib.file_digest(a.prompts.open('rb'), 'sha256').hexdigest(),
            'count': a.count, 'repetitions': a.repetitions}
run_file = a.output / 'run.json'
if a.resume:
    if not run_file.exists() or json.loads(run_file.read_text()) != run_info:
        p.error('resume inputs or binary differ from the original run')
else:
    run_file.write_text(json.dumps(run_info, indent=2) + '\n')
prompts = json.loads(a.prompts.read_text())['prompts']
runner = Path(__file__).with_name('f023c_run.py')
records = {}
for name, prompt in prompts.items():
    pairs = []
    for repetition in range(a.repetitions):
        order = ['reference', 'resident'] if repetition % 2 == 0 else ['resident', 'reference']
        pair = {}
        for variant in order:
            stem = a.output / f'{name}-{repetition}-{variant}'
            if a.resume and stem.with_suffix('.log').exists():
                try:
                    previous = json.loads(stem.with_suffix('.log').read_text())
                    dispatch_ok = (previous.get('cycles', 0) > 0 and previous.get('warmup_cycles', 0) > 0 and
                                   previous.get('resident_head_batches') == previous['cycles'] and
                                   (previous.get('draft_head_batches') == (previous['cycles'] if variant == 'resident' else 0)))
                    if (len(previous['generated_ids']) == a.count and
                        previous['token_ids'] == prompt['input_ids'] and dispatch_ok):
                        pair[variant] = previous
                        continue
                except (ValueError, KeyError):
                    pass
                retry = 1
                while (a.output / f'{name}-{repetition}-{variant}-retry{retry}.log').exists():
                    retry += 1
                stem = a.output / f'{name}-{repetition}-{variant}-retry{retry}'
            cmd = [sys.executable, '-B', str(runner), str(a.binary), str(a.target), str(a.draft),
                   str(a.config), str(stem.with_suffix('.manifest.json')), str(a.count),
                   *map(str, prompt['input_ids']), '--timeout', '1800', '--resident-head', '--warmup']
            if variant == 'resident':
                cmd.append('--resident-draft-head')
            with stem.with_suffix('.log').open('x') as out:
                subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
            pair[variant] = json.loads(stem.with_suffix('.log').read_text())
            if (not pair[variant]['cycles'] or not pair[variant]['warmup_cycles'] or
                pair[variant]['resident_head_batches'] != pair[variant]['cycles'] or
                pair[variant]['draft_head_batches'] != (pair[variant]['cycles'] if variant == 'resident' else 0)):
                raise RuntimeError(f'{name} repetition {repetition}: missing warmup or resident dispatch')
        if pair['reference']['generated_ids'] != pair['resident']['generated_ids']:
            raise RuntimeError(f'{name} repetition {repetition}: generated IDs differ')
        for field in ('cycles', 'proposed', 'accepted'):
            if pair['reference'][field] != pair['resident'][field]:
                raise RuntimeError(f'{name} repetition {repetition}: {field} differs')
        pairs.append(pair)
        print(name, repetition, 'IDs identical', flush=True)
    records[name] = {'pairs': pairs, 'decode_ms_median': {
        variant: statistics.median(pair[variant]['decode_ms'] for pair in pairs)
        for variant in ('reference', 'resident')}}
(a.output / 'results.json').write_text(json.dumps({'count': a.count, 'repetitions': a.repetitions,
                                                  'prompts': records}, indent=2) + '\n')
