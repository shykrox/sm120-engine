#!/usr/bin/env python3
"""Summarize Mission 02 raw measurements without losing unsuccessful cells."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / 'experiments' / 'mission-02'


def describe(values):
    if not values:
        return None
    center = median(values)
    return {'n': len(values), 'median': center, 'mad': median(abs(x - center) for x in values),
            'min': min(values), 'max': max(values)}


def collect(rows, keys, measurements, accepted):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for shape, records in sorted(groups.items()):
        valid = [row for row in records if accepted(row)]
        warm = [row for row in valid if int(row['sample']) >= 0]
        cold = [row for row in valid if int(row['sample']) < 0]
        yield {**dict(zip(keys, shape)),
               'warm': {name: describe([extract(row) for row in warm]) for name, extract in measurements.items()},
               'cold': [{name: extract(row) for name, extract in measurements.items()} for row in cold],
               'other': [row for row in records if not accepted(row)]}


def per_iteration(key):
    return lambda row: float(row[key]) * 1000 / int(row['iterations'])


def summaries(rows):
    if not rows:
        return []
    fields = rows[0].keys()
    if 'direction' in fields and 'reverse_seed' in fields:
        latency = per_iteration('host_ms')
        measurements = {'host_us': latency,
                        'main_event_us': per_iteration('event_ms'),
                        'logical_GBps': lambda row: int(row['bytes']) / latency(row) / 1000
                        * (2 if row['direction'] == 'ab+ba' else 1)}
        # Peer access records are kept in the raw log beside the timing rows.
        return list(collect((row for row in rows if row['record'] == 'measurement'),
                            ('case', 'direction', 'bytes'), measurements, lambda row: row['status'] == 'ok'))
    if 'nccl_version' in fields:
        latency = per_iteration('host_ms')
        measurements = {'host_us': latency, 'gpu_a_event_us': per_iteration('event_a_ms'),
                        'gpu_b_event_us': per_iteration('event_b_ms'),
                        'per_rank_payload_GBps': lambda row: int(row['bytes']) / latency(row) / 1000}
        return list(collect((row for row in rows if row['record'] != 'case'),
                            ('case', 'dtype', 'bytes', 'output_bytes'), measurements,
                            lambda row: row['record'] == 'measurement' and row['status'] == 'ok'))
    if 'kernel_ms' in fields:
        return list(collect(rows, ('mode', 'gpu', 'm', 'n', 'k'),
                            {**{key: lambda row, key=key: float(row[key]) for key in
                                ('kernel_ms', 'conversion_ms', 'host_ms', 'setup_ms', 'heuristic_ms')},
                             'kernel_TFLOPs': lambda row: 2 * int(row['m']) * int(row['n']) * int(row['k'])
                             / (float(row['kernel_ms']) * 1e9)},
                            lambda row: row['status'] == 'ok' and int(row['mismatch']) == 0))
    if 'pipeline_ms' in fields and 'phase' in fields:
        checked = {(row['mode'], row['gpu'], row['visible']) for row in rows
                   if row['phase'] == 'warm' and row['status'] == 'PASS'}
        keys = ('mode', 'gpu', 'visible', 'capacity')
        timing = {key: lambda row, key=key: float(row[key]) for key in
                  ('qk_ms', 'softmax_pv_ms', 'merge_ms', 'pipeline_ms')}
        cells = list(collect(({**row, 'sample': '-1' if row['phase'] == 'cold' else row['sample']}
                              for row in rows), keys, timing,
                             lambda row: row['status'] == 'PASS' or
                             (row['status'] == 'NOT_CHECKED' and (row['mode'], row['gpu'], row['visible']) in checked)))
        for cell in cells:
            cell['checked_observations'] = [row for row in rows if all(row[k] == cell[k] for k in keys)
                                            and row['status'] != 'NOT_CHECKED']
        return cells
    if 'launches' in fields:
        return list(collect(rows, ('mode', 'gpu', 'launches', 'mma_steps'),
                            {key: lambda row, key=key: float(row[key]) for key in
                             ('event_ms', 'host_ms', 'setup_ms')},
                            lambda row: row['status'] == 'ok' and row['mismatches'] == '0'))
    if 'mma_event_ms' in fields:
        return list(collect(rows, ('src', 'dst', 'bytes', 'mode'),
                            {key: lambda row, key=key: float(row[key]) for key in
                             ('mma_event_ms', 'copy_event_ms', 'host_ms')},
                            lambda row: row['status'] == 'ok' and row['mma_errors'] == row['copy_errors'] == '0'))
    if 'mismatches' in fields and 'host_ms' in fields:
        return list(collect(rows, ('src', 'dst', 'bytes'), {'host_us': lambda row: float(row['host_ms']) * 1000},
                            lambda row: row['status'] == 'ok' and row['mismatches'] == '0'))
    if 'mismatches' in fields and 'event_ms' in fields:
        return list(collect(rows, ('src', 'dst', 'bytes'), {'event_us': lambda row: float(row['event_ms']) * 1000},
                            lambda row: row['status'] == 'ok' and row['mismatches'] == '0'))
    if 'rate' in fields:
        return list(collect(rows, ('test', 'gpu', 'bytes'), {'rate': lambda row: float(row['rate']),
                                                          'event_us': per_iteration('event_ms')},
                            lambda row: int(row['error']) == 0))
    return rows


def load_runs():
    for path in sorted(RESULTS.glob('*/manifest.json')):
        manifest = json.loads(path.read_text())
        raw = path.with_name('stdout.csv')
        with raw.open(newline='') if raw.exists() else open('/dev/null') as stream:
            rows = list(csv.DictReader(stream))
        yield {'run': path.parent.name, 'status': manifest['status'],
               'input': str(raw.relative_to(RESULTS)) if raw.exists() else None,
               'records': len(rows), 'cells': summaries(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    output = RESULTS / 'summary.json'
    data = json.dumps(list(load_runs()), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.check:
        if output.read_text() != data:
            parser.exit(1, 'Summary differs from the raw measurements.\n')
    else:
        output.write_text(data)


if __name__ == '__main__':
    main()
