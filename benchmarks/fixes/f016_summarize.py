"""Summarize paired F016 runs; reject any non-bit-identical final logits or IDs."""
import argparse
import json
from pathlib import Path
import statistics
import struct

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
if a.output.exists():
    p.error('output must not already exist')

def read(path):
    return json.loads(path.read_text().splitlines()[0],
                      parse_int=lambda s: -0.0 if s == '-0' else int(s))

def bits(values):
    return b''.join(struct.pack('<f', value) for value in values)

runs = []
for base in sorted(a.directory.glob('baseline-*.json')):
    if '-idle-retry-' in base.name:
        continue
    suffix = base.name[len('baseline-'):]
    peer = a.directory / ('device-' + suffix)
    if not peer.is_file():
        raise SystemExit(f'missing candidate for {base}')
    x, y = read(base), read(peer)
    if x['token_ids'] != y['token_ids'] or x['generated_ids'] != y['generated_ids']:
        raise SystemExit(f'IDs differ: {suffix}')
    if len(x['last_logits']) != 248320 or bits(x['last_logits']) != bits(y['last_logits']):
        raise SystemExit(f'final logits differ: {suffix}')
    runs.append({'run': suffix[:-5], 'context': len(x['token_ids']),
                 'prefill_chunk': x.get('prefill_chunk', 1),
                 'generated_ids': x['generated_ids'], 'logits_bit_exact': True,
                 'baseline_prefill_ms': x['prefill_ms'], 'candidate_prefill_ms': y['prefill_ms'],
                 'baseline_decode_median_ms': statistics.median(x['decode_ms']),
                 'candidate_decode_median_ms': statistics.median(y['decode_ms']),
                 'baseline_traffic': x.get('expert_traffic_by_rank'),
                 'candidate_traffic': y.get('expert_traffic_by_rank')})
if not runs:
    raise SystemExit('no paired results')
a.output.write_text(json.dumps({'runs': runs}, indent=2) + '\n')
print(f'{len(runs)} pairs: IDs and {len(x["last_logits"])} final logits bit-identical')
