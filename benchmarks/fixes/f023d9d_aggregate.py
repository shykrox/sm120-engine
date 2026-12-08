"""Summarize paired F023D9C forwards and generated-token timings without traces."""
import argparse
import json
from pathlib import Path
import re
import statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('logs', type=Path, help='directory containing prompt-*-trial-*-*.log')
p.add_argument('--output', type=Path, help='write the complete compact JSON result')
a = p.parse_args()
results = {}
for path in sorted(a.logs.glob('prompt-*-trial-*.log')):
    match = re.search(r'prompt-(\d+)-trial-(\d+)-(base|resident)(?:-retry\d+)?', path.name)
    text = path.read_text()
    line = next((line for line in text.splitlines() if 'F023D9D_WARM generation' in line and ' PASS' in line), '')
    if not match or not line:
        continue
    ids = re.search(r'ids=([^ ]+)\s', line).group(1).strip(',').split(',')
    times = {key: float(value) for key, value in re.findall(r'(\w+_ms)=([0-9.]+)', line)}
    key = f'prompt-{match[1]}-{match[3]}'
    results.setdefault(key, []).append({'trial': int(match[2]), 'ids': ids, 'timings_ms': times,
                                       'emitted_tokens_per_second': len(ids)*1000/times['decode_ms']})
for key, rows in results.items():
    rows.sort(key=lambda row: row['trial'])
    print(key, 'n=', len(rows), 'median_tokens_per_s=', statistics.median(row['emitted_tokens_per_second'] for row in rows))
for prompt in range(1, 5):
    base, resident = results.get(f'prompt-{prompt}-base', []), results.get(f'prompt-{prompt}-resident', [])
    if len(base) != 3 or len(resident) != 3:
        raise SystemExit(f'incomplete paired prompt {prompt}')
    for left, right in zip(base, resident):
        if left['trial'] != right['trial'] or left['ids'] != right['ids'] or len(left['ids']) < 128:
            raise SystemExit(f'IDs or emission count differ for prompt {prompt}')
if a.output:
    a.output.write_text(json.dumps(results, indent=2) + '\n')
else:
    print(json.dumps(results, indent=2))
