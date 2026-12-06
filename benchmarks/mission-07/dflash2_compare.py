#!/usr/bin/env python3
"""Check a DFlash2 trace against a matched native sequential generation."""

import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(native, baseline, reference, prompt_length, eos_tokens):
    generated = native['generated_ids']
    require(generated == baseline['generated_ids'], 'DFlash2 generation differs from the native sequential target')
    require(bool(generated), 'no tokens were generated')
    cycles = native['dflash2']['cycles']
    require(bool(cycles), 'no DFlash2 cycles were performed')
    cursor = prompt_length
    emitted = [generated[0]]
    accepted = attempted = 0
    for index, cycle in enumerate(cycles):
        require(cycle['before'] == cursor, f'cycle {index} starts outside the committed cursor')
        require(cycle['anchor'] == emitted[-1], f'cycle {index} has the wrong anchor')
        targets = cycle['target_after_input_ids']
        proposals = cycle['proposed_ids'][:len(targets) - 1]
        matched = next((i for i, (a, b) in enumerate(zip(proposals, targets)) if a != b), len(proposals))
        require(cycle['accepted_proposals'] == matched, f'cycle {index} reports the wrong accepted length')
        eos = next((i for i, token in enumerate(targets[:matched + 1]) if token in eos_tokens), matched)
        end = eos + 1
        committed = min(end, matched)
        require(cycle['committed_proposals'] == committed, f'cycle {index} committed past EOS or rejection')
        if targets[eos] in eos_tokens:
            require(index == len(cycles) - 1 and len(generated) == len(emitted) + end,
                    f'cycle {index} did not terminate generation at EOS')
        cursor += committed + 1
        require(cycle['after'] == cursor, f'cycle {index} did not roll back to the committed prefix')
        emitted.extend(targets[:end])
        accepted += matched
        attempted += len(proposals)
    tail = len(generated) - len(emitted)
    require(tail in (0, 1) and generated[:len(emitted)] == emitted, 'cycle output does not reconstruct the generation')
    require(native['logical_position'] == cursor + tail, 'final target cursor differs from the committed prefix')
    require(native['dflash2']['conditioned_rows'] <= cycles[-1]['before'], 'draft conditioned uncommitted rows')
    result = {
        'generated_ids': generated,
        'native_sequential_match': True,
        'cycles': len(cycles),
        'accepted_proposals': accepted,
        'attempted_proposals': attempted,
        'acceptance_fraction': accepted / attempted,
        'logical_position': native['logical_position'],
        'conditioned_rows': native['dflash2']['conditioned_rows'],
        'all_block_argmax_checked': all(cycle.get('sequential_oracle') == 'passed' for cycle in cycles),
    }
    if reference is not None:
        result['sglang_generated_ids_match'] = generated == reference['sglang_generated_ids']
        result['sglang_first_anchor_match'] = cycles[0]['anchor'] == reference['anchor_id']
        result['sglang_first_proposal_match'] = cycles[0]['proposed_ids'] == reference['proposal_ids']
        if 'candidate_ids' in cycles[0]:
            candidates = cycles[0]['candidate_ids']
            reference_candidates = reference['candidate_ids']
            result['sglang_first_candidate_overlap'] = [
                len(set(a) & set(b)) for a, b in zip(candidates, reference_candidates, strict=True)
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--prompt-length', type=int, required=True)
    parser.add_argument('--eos', type=int, nargs='+', default=[151643, 151645])
    options = parser.parse_args()
    native = json.loads(options.native.read_text())
    baseline = json.loads(options.baseline.read_text())
    reference = json.loads(options.reference.read_text()) if options.reference else None
    outcome = compare(native, baseline, reference, options.prompt_length, options.eos)
    print(json.dumps(outcome, indent=2))


if __name__ == '__main__':
    main()
