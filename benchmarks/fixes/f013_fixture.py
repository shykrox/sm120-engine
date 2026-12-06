"""Extract one archived, real block-0 activation as text for F013 probes."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('trace', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--position', type=int, default=9)
parser.add_argument('--field', choices=['attention_input', 'gdn_gated'], required=True)
args = parser.parse_args()
trace = json.loads(args.trace.read_text())
values = trace['tokens'][args.position][args.field]
if len(values) != {'attention_input': 2048, 'gdn_gated': 4096}[args.field]:
    raise SystemExit('unexpected activation dimensions')
with args.output.open('x') as out:
    out.write(' '.join(map(str, values)) + '\n')
