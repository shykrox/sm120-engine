"""Extract compact per-token measurements from paired F016 runs."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('output', type=Path)
p.add_argument('directories', nargs='+', type=Path)
a = p.parse_args()
if a.output.exists(): p.error('output must be new')
rows = []
for root in a.directories:
    for base in sorted(root.glob('baseline-*.json')):
        if '-idle-retry-' in base.name: continue
        peer = root / ('device-' + base.name[9:])
        x, y = json.loads(base.read_text()), json.loads(peer.read_text())
        rows.append({'campaign':root.name, 'pair':base.name[9:-5], 'context':len(x['token_ids']),
            'chunk':x.get('prefill_chunk',1), 'ids_equal':x['generated_ids']==y['generated_ids'],
            'baseline':{'load_ms':x['load_ms'],'ttft_ms':x['prefill_ms'],'decode_ms':x['decode_ms']},
            'candidate':{'load_ms':y['load_ms'],'ttft_ms':y['prefill_ms'],'decode_ms':y['decode_ms']}})
if not rows: raise SystemExit('no paired results')
a.output.write_text(json.dumps({'pairs':rows},indent=2)+'\n')
print(f'{len(rows)} pairs')
