"""Summarize matched F024B CLI outputs; never count prefill as decode."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('outputs',nargs='+',type=Path)
a=p.parse_args(); records=[]
for path in a.outputs:
    data=json.loads(path.read_text()); times=data['decode_ms']; logits=data['last_logits']
    if len(data['generated_ids']) != 32 or len(times) != 31 or len(logits) != 248320:
        raise SystemExit(f'{path}: expected 32 emissions and full last logits')
    raw=struct.pack(f'<{len(logits)}f',*logits)
    records.append({'file':str(path),'input_ids':len(data['token_ids']),
                    'generated_ids':data['generated_ids'],
                    'last_logits_sha256_f32le':hashlib.sha256(raw).hexdigest(),
                    'decode_ms_median':statistics.median(times),
                    'decode_tokens_per_second':1000*len(times)/sum(times),
                    'prefill_ms':data['prefill_ms'],'load_ms':data['load_ms']})
print(json.dumps(records,indent=2))
