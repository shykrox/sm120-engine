"""Extract a real SGLang TP2 draft block as input for the native verifier."""

import argparse
import hashlib
import json
from pathlib import Path


RESULT = 'M06_DFLASH2_RESULT='
PROPOSAL = 'M06_DFLASH2_PROPOSAL='


def lines(raw, marker):
    return [json.loads(line[len(marker):]) for line in raw.splitlines() if line.startswith(marker)]


def extract(path):
    raw = path.read_bytes()
    log = raw.decode()
    records = sorted(lines(log, PROPOSAL), key=lambda row: row['tp_rank'])
    if [row['tp_rank'] for row in records] != [0, 1]:
        raise ValueError('Expected exactly one real proposal from each TP rank')
    first, second = records
    for key in ('anchor_id', 'proposal_ids', 'hidden_dtype', 'hidden_shape'):
        if first[key] != second[key]:
            raise ValueError(f'The TP ranks disagree on {key}')
    result, = lines(log, RESULT)
    if result['mode'] != 'dflash2' or result['trace_proposal'] is not True:
        raise ValueError('Expected DFlash2 trace mode')
    prompt = result['input_ids'][0]
    trial = result['trials'][0]
    if trial['prompt_tokens'] != len(prompt) or trial['generated_ids'][0] != first['anchor_id']:
        raise ValueError('SGLang traced an anchor outside the measured first proposal')
    proposals = first['proposal_ids']
    candidate_ids = first['candidate_ids']
    if len(proposals) != 7 or len(candidate_ids) != 7 or any(
            len(candidates) != 16 or proposal not in candidates
            for proposal, candidates in zip(proposals, candidate_ids, strict=True)):
        raise ValueError('Unexpected DFlash2 proposal geometry or candidate selection')
    return {'prompt_ids': prompt, 'input_ids': [*prompt, first['anchor_id']], 'proposal_ids': proposals,
            'anchor_id': first['anchor_id'], 'candidate_ids': candidate_ids,
            'sglang_generated_ids': trial['generated_ids'], 'sglang_image': result['image'],
            'draft_revision': result['draft_revision'], 'tp_ranks': [0, 1],
            'hidden_dtype': first['hidden_dtype'], 'hidden_shape': first['hidden_shape'],
            'hidden_sha256_by_rank': {str(row['tp_rank']): row['hidden_sha256'] for row in records},
            'candidate_ids_match_ranks': first['candidate_ids'] == second['candidate_ids'],
            'trace_stdout_sha256': hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_stdout', type=Path)
    options = parser.parse_args()
    print(json.dumps(extract(options.trace_stdout), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
