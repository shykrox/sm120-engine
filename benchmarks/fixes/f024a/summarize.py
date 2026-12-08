#!/usr/bin/env python3
import json
import sys
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
records = []
for line in lines:
    if line.startswith('TRACE '):
        fields = dict(part.split('=', 1) for part in line.split()[1:])
        records.append(fields)
result = {
    'base': '9ed0ebc22654eb1e82b7dec476774fcb71be17ba',
    'scope': 'four forced positions; diagnostic routing intervention; not a qualified TP2 backend',
    'projection': [x for x in lines if x.startswith('PROJECTION row=')],
    'layers': records,
    'forced_route': [x for x in lines if x.startswith('FORCED_ROUTE ')],
    'final': [x for x in lines if x.startswith('F024 layer0 output ')],
}
if len(records) != 160 or len(result['forced_route']) != 1 or len(result['final']) != 1:
    raise SystemExit('incomplete F024A evidence')
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + '\n')
