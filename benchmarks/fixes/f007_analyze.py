"""Summarize paired F007 outputs and sampled concurrent GPU activity."""
import argparse
import json
from pathlib import Path
import subprocess
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    subprocess.run([sys.executable, '-B', str(ROOT / 'benchmarks/fixes/f006_summarize.py'),
                    str(args.directory), '--output', str(args.output)], check=True)
    result = json.loads(args.output.read_text())
    for key, group in result.items():
        for sample in group['samples']:
            manifest = args.directory / f"{key}-{sample['run']}" / 'manifest.json'
            data = json.loads(manifest.read_text())
            usage = [s['gpu'] for s in data.get('samples', []) if len(s.get('gpu', [])) == 2]
            if usage:
                sample['nvml_samples'] = len(usage)
                sample['median_gpu_utilization_percent'] = [statistics.median(float(pair[i]['utilization.gpu [%]']) for pair in usage) for i in range(2)]
                sample['peak_gpu_utilization_percent'] = [max(float(pair[i]['utilization.gpu [%]']) for pair in usage) for i in range(2)]
                sample['both_gpus_nonzero_utilization_samples'] = sum(
                    all(float(g['utilization.gpu [%]']) > 0 for g in pair) for pair in usage)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
