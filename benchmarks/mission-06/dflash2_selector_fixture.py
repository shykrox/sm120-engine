"""Build a CPU golden fixture for the actual SGLang DFlash2 candidate selector."""

import argparse
import json
from pathlib import Path

from dflash2_sglang import DRAFT_REV, DRAFT_SHA, IMAGE, normalized_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    options = parser.parse_args()

    import torch
    from safetensors import safe_open
    from sglang.srt.models import dflash

    torch.set_num_threads(4)
    config = normalized_config((options.checkpoint / 'config.json').read_bytes())
    settings = config['dflash_config']
    width, vocab = config['hidden_size'], config['vocab_size']
    slots, top_k, rank = settings['block_size'] - 1, settings['selector_top_k'], settings['selector_rank']
    # Use the SGLang functions before torch.compile to isolate their semantics on CPU.
    for name in ('_score_edges', '_follow_maps'):
        function = getattr(dflash, name)
        setattr(dflash, name, getattr(function, '_torchdynamo_orig_callable', function))
    with torch.device('meta'):
        selector = dflash.CandidateSelector(hidden_size=width, vocab_size=vocab, state_rank=rank, top_k=top_k)
    with safe_open(options.checkpoint / 'model.safetensors', framework='pt', device='cpu') as checkpoint:
        weights = {name: checkpoint.get_tensor('candidate_selector.' + name) for name in selector.state_dict()}
        selector.load_state_dict(weights, assign=True)
    columns = torch.arange(width).view(1, -1)
    positions = torch.arange(slots).view(-1, 1)
    candidates = torch.arange(top_k).view(1, -1)
    hidden = (((columns * 17 + positions * 13) % 127 - 63) / 64).to(torch.bfloat16).unsqueeze(0)
    candidate_ids = ((candidates * 8191 + positions * 97 + 1009) % vocab).unsqueeze(0)
    unary = (((positions * 3 + candidates * 7) % 29 - 14) / 8).to(torch.float32).unsqueeze(0)
    anchor = torch.tensor([155])
    with torch.inference_mode():
        projected = selector.hidden_projection(hidden)
        scores = selector.build_lattice(candidate_ids=candidate_ids, unary_logits=unary,
                                        hidden_states=hidden, anchor_token_ids=anchor)
        ids, q = selector.sample_path(candidate_ids=candidate_ids, scores=scores,
                                      uniforms=torch.zeros(1, slots), temperatures=torch.ones(1),
                                      greedy_mask=torch.ones(1, dtype=torch.bool))
        selected = []
        predecessor = int(anchor[0])
        for step in range(slots):
            previous = selector.predecessor_codebook[predecessor] * projected[0, step]
            successors = selector.successor_codebook[candidate_ids[0, step]]
            row = (successors @ previous) + unary[0, step]
            column = int(row.argmax())
            assert column == int(q[0, step].argmax())
            predecessor = int(candidate_ids[0, step, column])
            selected.append(predecessor)
        if ids.tolist() != [selected]:
            raise ValueError('Sequential reference disagrees with SGLang selector')
    fixture = {'model_revision': DRAFT_REV, 'model_shard_sha256': DRAFT_SHA, 'sglang_image': IMAGE,
               'sglang_source_sha': '888fd08012199b28e89bdee100497439c473fbf9',
               'precision': {'selector': 'BF16 parameters and inputs; FP32 unary logits', 'backend': 'PyTorch CPU'},
               'hidden_formula': '((column * 17 + slot * 13) % 127 - 63) / 64, cast BF16',
               'anchor_id': int(anchor[0]), 'candidate_ids': candidate_ids[0].tolist(),
               'unary_logits': unary[0].tolist(), 'bf16_hidden_projection': projected[0].tolist(),
               'edge_scores': scores[0].tolist(), 'proposal_ids': selected, 'greedy_q': q[0].tolist()}
    print(json.dumps(fixture, separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    main()
