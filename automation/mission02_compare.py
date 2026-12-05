#!/usr/bin/env python3
"""Compare complete matching matmul cells in the experimental registry."""

import argparse
import hashlib
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / 'experiments' / 'mission-02'


def candidates(summary, gpu, shape):
    for run in summary:
        if run['status'] != 'ran' or run['run'] != f'matmul-qwen-gpu{gpu}':
            continue
        manifest = json.loads((RESULTS / run['run'] / 'manifest.json').read_text())
        device = next(row for row in manifest['samples'][0]['gpu'] if row['index'] == str(gpu))
        for cell in run['cells']:
            if [int(cell[axis]) for axis in ('m', 'n', 'k')] != shape:
                continue
            identity = {'source_sha256': manifest['source_sha256'], 'image_digest': manifest['image_digest'],
                        'driver': device['driver_version'], 'gpu_uuid': device['uuid'], 'arch': 'sm_120a',
                        'run': run['run'], 'shape_mnk': shape, 'mode': cell['mode'],
                        'command': manifest['run_command'][-(len(manifest['args']) + 2):]}
            config_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            host = cell['warm']['host_ms']
            eligible = not cell['other'] and host is not None and host['n'] >= 7
            yield {'config_id': config_id, 'identity': identity, 'synthetic_gate': eligible,
                   'host_ms': host, 'kernel_ms': cell['warm']['kernel_ms'],
                   'conversion_ms': cell['warm']['conversion_ms'], 'failures': cell['other'],
                   'promotion': 'pending_model_quality_memory_and_stability'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('m', type=int)
    parser.add_argument('n', type=int)
    parser.add_argument('k', type=int)
    parser.add_argument('--gpu', choices=(0, 1), type=int, default=0)
    args = parser.parse_args()
    summary = json.loads((RESULTS / 'summary.json').read_text())
    matching = list(candidates(summary, args.gpu, [args.m, args.n, args.k]))
    if not matching:
        parser.error('No pre-recorded cell for this exact shape and GPU.')
    matching.sort(key=lambda result: result['host_ms']['median'] if result['synthetic_gate'] else float('inf'))
    print(json.dumps(matching, indent=2))


if __name__ == '__main__':
    main()
