"""Summarize same-prompt 32-token CapyFlash and F007 guarded runs."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    capy, engine = [], []
    for i in range(1, 4):
        c = json.loads((a.directory / f'capy-{i}.json').read_text())
        e = json.loads((a.directory / f'f007-paired-{i}.json').read_text())
        t = c['result']['timings']
        capy.append({'run': i, 'load_ms': c['load_s'] * 1000, 'request_ms': c['request_s'] * 1000,
                     'prompt_ms': t['prompt_ms'], 'prompt_tokens': t['prompt_n'],
                     'output_tokens': t['predicted_n'], 'decode_ms_per_token': t['predicted_per_token_ms']})
        engine.append({'run': i, 'load_ms': e['load_ms'], 'prefill_ms': e['prefill_ms'],
                       'prompt_ids': e['token_ids'], 'generated_ids': e['generated_ids'],
                       'decode_median_ms': statistics.median(e['decode_ms'])})
    result = {'prompt': capy and c['prompt'], 'capy': capy, 'f007': engine,
              'capy_decode_median_ms': statistics.median(x['decode_ms_per_token'] for x in capy),
              'f007_decode_median_ms': statistics.median(x['decode_median_ms'] for x in engine),
              'caveat': 'Different engines and QSA KV representation; outputs differ. Capy server predicted token mean vs engine median of inter-token timings.'}
    a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
