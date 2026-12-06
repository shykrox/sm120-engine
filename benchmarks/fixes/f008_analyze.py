"""Summarize paired F008 runner JSON without retaining full logits in Git."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct


def digest(values):
    return hashlib.sha256(b''.join(struct.pack('<f', value) for value in values)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, help='directory containing baseline and aligned runs')
    args = parser.parse_args()
    result = {}
    for context in ('short', '4096', '8192'):
        baseline = []
        for config in ('baseline', 'device'):
            samples = []
            for run in range(1, 4):
                directory = args.baseline_dir if args.baseline_dir and config != 'device' else args.directory
                file = directory / f'{config}-{context}-{run}.json'
                if not file.exists() or not file.stat().st_size:
                    continue
                data = json.loads(file.read_text())
                sample = {'run': run, 'generated_ids': data['generated_ids'],
                          'logits_count': len(data['last_logits']), 'logits_sha256_f32le': digest(data['last_logits']),
                          'decode_median_ms': statistics.median(data['decode_ms']), 'decode_ms': data['decode_ms'],
                          'prefill_ms': data['prefill_ms'], 'load_ms': data['load_ms']}
                manifest_file = directory / f'{config}-{context}-{run}' / 'manifest.json'
                if manifest_file.exists():
                    manifest = json.loads(manifest_file.read_text())
                    sample['binary_sha256'] = manifest.get('binary_sha256')
                    gpu_samples = [item['gpu'] for item in manifest.get('samples', []) if len(item.get('gpu', [])) >= 2]
                    if gpu_samples:
                        sample['peak_gpu_mib'] = [max(float(gpu[i]['memory.used [MiB]']) for gpu in gpu_samples) for i in range(2)]
                        sample['median_gpu_power_watts'] = [statistics.median(float(gpu[i]['power.draw [W]']) for gpu in gpu_samples) for i in range(2)]
                        sample['median_gpu_utilization_percent'] = [statistics.median(float(gpu[i]['utilization.gpu [%]']) for gpu in gpu_samples) for i in range(2)]
                        sample['nvml_samples'] = len(gpu_samples)
                        sample['both_gpus_nonzero_utilization_samples'] = sum(all(float(g['utilization.gpu [%]']) > 0 for g in gpu) for gpu in gpu_samples)
                if config == 'baseline':
                    baseline.append(data)
                elif len(baseline) >= run:
                    reference = baseline[run - 1]
                    sample['ids_match_baseline'] = data['generated_ids'] == reference['generated_ids']
                    sample['logits_bitwise_match_baseline'] = digest(data['last_logits']) == digest(reference['last_logits'])
                    sample['logits_differing'] = sum(a != b for a, b in zip(data['last_logits'], reference['last_logits']))
                    sample['logits_max_abs'] = max(abs(a - b) for a, b in zip(data['last_logits'], reference['last_logits']))
                samples.append(sample)
            if samples:
                result[f'{config}-{context}'] = {'samples': samples,
                    'median_of_decode_medians_ms': statistics.median(x['decode_median_ms'] for x in samples),
                    'median_prefill_ms': statistics.median(x['prefill_ms'] for x in samples)}
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
