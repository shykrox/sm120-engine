"""Summarize paired F017 outputs, retaining numerical differences and timing samples."""
import argparse
import json
from pathlib import Path
import struct
import math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path); p.add_argument('output',type=Path)
a = p.parse_args()
if a.output.exists(): p.error('output must be new')
def read(path):
    return json.loads(path.read_text().splitlines()[0],parse_int=lambda s:-0.0 if s=='-0' else int(s))
rows=[]
for base in sorted(a.directory.glob('baseline-*.json')):
    if '-idle-retry-' in base.name: continue
    suffix=base.name[9:]; peer=a.directory/('device-'+suffix)
    x,y=read(base),read(peer)
    if len(x['last_logits'])!=len(y['last_logits']): raise SystemExit(f'logit length mismatch: {suffix}')
    diffs=[abs(u-v) for u,v in zip(x['last_logits'],y['last_logits'])]
    if not all(math.isfinite(z) for z in diffs): raise SystemExit(f'nonfinite logits: {suffix}')
    unequal=sum(struct.pack('<f',u)!=struct.pack('<f',v) for u,v in zip(x['last_logits'],y['last_logits']))
    rows.append({'case':suffix[:-5], 'context':len(x['token_ids']),
       'input_ids_equal':x['token_ids']==y['token_ids'], 'generated_ids_equal':x['generated_ids']==y['generated_ids'],
       'baseline_generated_ids':x['generated_ids'],'candidate_generated_ids':y['generated_ids'],
       'logits_count':len(diffs),'logits_bit_different':unequal,'logits_max_abs':max(diffs),
       'logits_rms':math.sqrt(sum(z*z for z in diffs)/len(diffs)),
       'baseline':{'chunk':x.get('prefill_chunk',1),'ttft_ms':x['prefill_ms'],'load_ms':x['load_ms'],'decode_ms':x['decode_ms']},
       'candidate':{'chunk':y.get('prefill_chunk',1),'ttft_ms':y['prefill_ms'],'load_ms':y['load_ms'],'decode_ms':y['decode_ms']}})
if not rows: raise SystemExit('no pairs')
a.output.write_text(json.dumps({'pairs':rows},indent=2)+'\n')
print(f'{len(rows)} pairs summarized')
