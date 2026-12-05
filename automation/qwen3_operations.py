#!/usr/bin/env python3
"""Derive and verify the Qwen3-8B operation manifest from pinned checkpoint metadata."""

import argparse
import json
from math import prod
from pathlib import Path

DESIGN = Path(__file__).resolve().parents[1] / 'design' / 'mission-02'


def operations(reference):
    cfg = reference['config']
    if cfg['architectures'] != ['Qwen3ForCausalLM'] or cfg['tie_word_embeddings'] or cfg['attention_bias']:
        raise ValueError('This manifest describes the pinned dense unshared, bias-free Qwen3 model')
    hidden = cfg['hidden_size']
    width = cfg['head_dim']
    q = cfg['num_attention_heads']
    kv = cfg['num_key_value_heads']
    ffn = cfg['intermediate_size']
    vocab = cfg['vocab_size']
    weights = reference['weight_map']
    result = []
    used = set()

    def emit(layer, operation, dims, backends, precisions, tensor=None, shape=None):
        data = dict(layer=layer, operation=operation, dimensions=dims, backends=backends, precisions=precisions)
        if tensor:
            if tensor in used or tensor not in weights:
                raise ValueError(f'Unexpected tensor {tensor}')
            used.add(tensor)
            data.update(tensor=tensor, shape=shape, params=prod(shape), shard_file=weights[tensor])
        result.append(data)

    dense = ['cuBLASLt', 'CUTLASS/CuTe SM120', 'FlashInfer', 'specialized GEMV']
    float_types = ['BF16', 'FP16', 'FP8', 'MXFP8', 'NVFP4 W4A4', 'NVFP4 storage with W4A16']
    emit(None, 'embedding', ['T', hidden], ['row gather'], ['BF16', 'FP8 to validate'],
         'model.embed_tokens.weight', [vocab, hidden])
    for layer in range(cfg['num_hidden_layers']):
        base = f'model.layers.{layer}'
        emit(layer, 'attention RMSNorm', ['T', hidden], ['fused RMSNorm/quantize'], ['F32 statistics', 'BF16 output'],
             f'{base}.input_layernorm.weight', [hidden])
        for name, channels in [('q', q * width), ('k', kv * width), ('v', kv * width)]:
            emit(layer, f'{name.upper()} projection', ['T', channels, hidden], dense, float_types,
                 f'{base}.self_attn.{name}_proj.weight', [channels, hidden])
        for name, heads in [('q', q), ('k', kv)]:
            emit(layer, f'{name.upper()} RMSNorm', ['T', heads, width], ['RMSNorm/RoPE epilogue'], ['F32 statistics', 'BF16 output'],
                 f'{base}.self_attn.{name}_norm.weight', [width])
        emit(layer, 'RoPE Q/K', ['T', q + kv, width], ['fused rotate/write'], ['F32 angles', 'BF16 baseline'])
        emit(layer, 'write paged KV', ['T', 2, kv, width], ['FlashInfer writer', 'offline layout prototype'],
             ['BF16', 'FP8', 'INT8', 'E2M1 with per-block UE4M3'])
        emit(layer, 'QK with causal mask and GQA', [q, 'Tq', 'S', width],
             ['FlashAttention', 'FlashInfer FA2/XQA', 'native FP4 paged prototype'],
             ['BF16 compute', '16-bit MMA with decompression', 'block-scaled FP4 with F32 accumulation'])
        emit(layer, 'online softmax and reduce', [q, 'Tq', 'S'], ['online softmax', 'Split-KV merge'], ['F32'])
        emit(layer, 'PV with GQA', [q, 'Tq', width, 'S'], ['FlashInfer', 'V-transposed native FP4 feasibility'],
             ['BF16 compute', 'FP4 P/V experimental', 'F32 accumulation'])
        emit(layer, 'O projection', ['T', hidden, q * width], dense, float_types,
             f'{base}.self_attn.o_proj.weight', [hidden, q * width])
        emit(layer, 'attention residual', ['T', hidden], ['fused add/RMSNorm'], ['BF16', 'F32 intermediate'])
        emit(layer, 'MLP RMSNorm', ['T', hidden], ['fused RMSNorm/quantize'], ['F32 statistics', 'BF16 output'],
             f'{base}.post_attention_layernorm.weight', [hidden])
        for name in ('gate', 'up'):
            emit(layer, f'{name} projection', ['T', ffn, hidden], dense, float_types,
                 f'{base}.mlp.{name}_proj.weight', [ffn, hidden])
        emit(layer, 'SiLU(gate) times up', ['T', ffn], ['fused epilogue'], ['BF16', 'F32 intermediate'])
        emit(layer, 'down projection', ['T', hidden, ffn], dense, float_types,
             f'{base}.mlp.down_proj.weight', [hidden, ffn])
        emit(layer, 'MLP residual', ['T', hidden], ['fused add'], ['BF16', 'F32 intermediate'])
    emit(None, 'final RMSNorm', ['T_logits', hidden], ['fused RMSNorm'], ['F32 statistics', 'BF16 output'],
         'model.norm.weight', [hidden])
    emit(None, 'untied LM head', ['T_logits', vocab, hidden], dense, ['BF16 baseline', 'FP8/NVFP4 require quality test'],
         'lm_head.weight', [vocab, hidden])
    emit(None, 'sampling / speculative verification', ['T_logits', vocab], ['GPU sampling', 'exact rejection'], ['F32 distributions'])
    params = sum(op.get('params', 0) for op in result)
    if used != set(weights) or 2 * params != reference['weight_map_metadata']['total_size']:
        raise ValueError('Derived shapes disagree with the checkpoint index or BF16 size')
    return dict(revision=reference['revision'], tensor_count=len(used), parameters=params,
                model_bytes_bf16=2 * params, gqa_group=q // kv, operations=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    reference = json.loads((DESIGN / 'qwen3-reference.json').read_text())
    manifest = operations(reference)
    serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    destination = DESIGN / 'qwen3-operations.json'
    if args.check:
        if destination.read_text() != serialized:
            raise SystemExit('Operation manifest differs from pinned metadata')
    else:
        destination.write_text(serialized)
    print(f"{manifest['tensor_count']} tensors, {manifest['parameters']} parameters, {len(manifest['operations'])} operation entries")


if __name__ == '__main__':
    main()
