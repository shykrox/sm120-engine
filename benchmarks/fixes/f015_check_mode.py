"""Validate F015 capture evidence and exact IDs/logits against its F014 witness."""
import argparse
import json
from pathlib import Path
import re
import struct
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline', type=Path)
p.add_argument('candidate', type=Path)
p.add_argument('stderr', type=Path)
a = p.parse_args()
def read(path):
    return json.loads(path.read_text().splitlines()[0], parse_int=lambda s: -0.0 if s == '-0' else int(s))
x, y = read(a.baseline), read(a.candidate)
if y['backend'] != 'f015-layer' or y['layers_executed'] != 40:
    raise SystemExit('F015 layer mode did not execute all layers')
if x['token_ids'] != y['token_ids'] or x['generated_ids'] != y['generated_ids']:
    raise SystemExit('token histories differ')
if len(x['last_logits']) != 248320 or len(y['last_logits']) != 248320:
    raise SystemExit('invalid vocabulary size')
for i, (left, right) in enumerate(zip(x['last_logits'], y['last_logits'])):
    if struct.pack('<f', left) != struct.pack('<f', right):
        raise SystemExit(f'logit differs at {i}')
if not re.search(r'F015_CAPTURE nodes=[1-9][0-9]*', a.stderr.read_text()):
    raise SystemExit('no actual layer capture was recorded')
print('F015 layer captured; IDs and logits bitwise equal')
