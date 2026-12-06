"""Run the four F008 HC/Q8 builds with the same guarded F007 generation."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

from f006_summarize import digest


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'benchmarks/mission-12/run_profile.py'
MODES = ('reference', 'hc-only', 'q8-only', 'hc-q8')
# Each mode runs in each order position over four rounds.
ORDERS = ((0, 1, 2, 3), (1, 3, 0, 2), (3, 2, 1, 0), (2, 0, 3, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='parent directory of the four f008-* builds')
    parser.add_argument('pack', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repetitions', type=int, default=4)
    parser.add_argument('--context', type=int, default=10)
    parser.add_argument('--prefill-chunk', type=int, default=1)
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--nsys', action='store_true')
    args = parser.parse_args()
    if args.repetitions < 1 or args.context < 1 or args.timeout < 1 or not 1 <= args.prefill_chunk <= 64:
        parser.error('repetitions, context and timeout must be positive, and chunk must be between 1 and 64')
    pack = args.pack.resolve(strict=True)
    binaries = [(args.build / f'f008-{mode}/sm120-qwen4-cuda').resolve(strict=True) for mode in MODES]
    out = args.output.resolve()
    out.mkdir()
    samples = {mode: [] for mode in MODES}
    expected = None
    all_match = True
    for repetition in range(args.repetitions):
        for order, index in enumerate(ORDERS[repetition % len(ORDERS)]):
            mode = MODES[index]
            name = f'{mode}-{repetition + 1}'
            command = [sys.executable, '-B', str(RUNNER), str(binaries[index]), str(pack), str(out / name),
                       '--mode', 'generate-f007-device', '--context', str(args.context),
                       '--prefill-chunk', str(args.prefill_chunk), '--tokens', '8', '--timeout', str(args.timeout)]
            if args.nsys:
                command.extend(['--nsys', '--graph-nodes'])
            stdout = out / (name + '.json')
            with stdout.open('x') as result, (out / (name + '.stderr')).open('x') as stderr:
                subprocess.run(command, stdout=result, stderr=stderr, check=True)
            data = next(json.loads(line) for line in stdout.read_text().splitlines() if line.startswith('{"backend"'))
            manifest = json.loads((out / name / 'manifest.json').read_text())
            if manifest['returncode'] or not manifest['container_removed']:
                raise RuntimeError(f'{name} did not finish and clean up normally')
            logits = data['last_logits']
            fingerprint = (data['token_ids'], data['generated_ids'], len(logits), digest(logits))
            if expected is None:
                expected = fingerprint
            identical = fingerprint == expected
            all_match &= identical
            if data['layers_executed'] != 40 or len(data['decode_ms']) != 7 or len(logits) != 248320:
                raise RuntimeError(f'{name} did not execute the full Feyd89 fixture')
            statistics_sample = {
                'round': repetition + 1, 'order': order + 1, 'binary_sha256': manifest['binary_sha256'],
                'generated_ids': data['generated_ids'], 'logits_count': len(logits), 'logits_sha256_f32le': fingerprint[3],
                'identical_to_reference': identical, 'prefill_ms': data['prefill_ms'], 'load_ms': data['load_ms'],
                'decode_ms': data['decode_ms'], 'median_decode_ms': statistics.median(data['decode_ms']),
            }
            samples[mode].append(statistics_sample)
            print(f"{name} decode={statistics_sample['median_decode_ms']:.3f} ms identical={identical}", flush=True)

    summary = {'input_ids': expected[0], 'prefill_chunk': args.prefill_chunk, 'nsys': args.nsys,
               'all_match': all_match, 'modes': {}}
    for mode, runs in samples.items():
        summary['modes'][mode] = {
            'median_decode_ms': statistics.median(run['median_decode_ms'] for run in runs),
            'median_prefill_ms': statistics.median(run['prefill_ms'] for run in runs), 'runs': runs,
        }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not all_match:
        raise SystemExit('A variant differs from the reference. Results are retained.')


if __name__ == '__main__':
    main()
