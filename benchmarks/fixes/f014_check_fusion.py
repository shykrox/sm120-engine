"""Check a F014 binary and paired outputs; include signed zero in FP32 comparisons."""
import argparse
import json
from pathlib import Path
import struct

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--symbol', default='f014_gate_up_swiglu')
p.add_argument('binary', type=Path)
p.add_argument('baseline', type=Path)
p.add_argument('candidate', type=Path)
a = p.parse_args()
if a.symbol.encode('ascii') not in a.binary.read_bytes():
    raise SystemExit('F014 fused kernel not present')
def read(path):
    return json.loads(path.read_text(), parse_int=lambda s: -0.0 if s == '-0' else int(s))
x, y = read(a.baseline), read(a.candidate)
if x['generated_ids'] != y['generated_ids'] or len(x['last_logits']) != 248320 or len(y['last_logits']) != 248320:
    raise SystemExit('IDs or logit dimensions differ')
for i, (a, b) in enumerate(zip(x['last_logits'], y['last_logits'])):
    if struct.pack('<f', a) != struct.pack('<f', b):
        raise SystemExit(f'logit differs at {i}')
print('F014 kernel present; generated IDs and logits bitwise equal')
