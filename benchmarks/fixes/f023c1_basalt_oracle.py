"""Compare one F023C activation dump with a CPU model of Basalt's draft.

The reference follows the BF16-weight path of Basalt 4b9700 for one
committed target row and an eight-row draft block. CPU matmul, rsqrt
and transcendental functions approximate the CUDA arithmetic.
"""

import argparse
import hashlib
import json
import math
import mmap
import struct
from pathlib import Path

import torch
import torch.nn.functional as F


BASALT_COMMIT = '4b9700c3a438f5de12df57c228c42c9e7a12bd21'
DRAFT_SHA256 = '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'
L2_LIMIT = 0.02
DUMP_MARKER = 'F023C_ORACLE_JSON='
LAYERS, ROWS, HIDDEN = 5, 8, 2048
Q_HEADS, KV_HEADS, HEAD_DIM, GROUP_WIDTH = 16, 2, 128, 16
STAGES = (
    'attention_rms', 'attention_input_conv', 'q_projection', 'gqa',
    'post_attention_rms', 'mlp_input_conv', 'down_projection', 'next_rms',
)


def pack_sections(pack):
    if len(pack) < 64 or pack[:8] != b'BASALTMF':
        raise ValueError('invalid Basalt pack header')
    version, count = struct.unpack_from('<II', pack, 8)
    if version != 2 or count > (min(65536, len(pack)) - 64) // 128:
        raise ValueError('unsupported Basalt section table')
    sections = {}
    for index in range(count):
        entry = 64 + 128 * index
        name = pack[entry:entry + 64].split(b'\0', 1)[0].decode('ascii')
        start, length = struct.unpack_from('<QQ', pack, entry + 64)
        if name in sections or start > len(pack) or length > len(pack) - start:
            raise ValueError(f'invalid Basalt section {name}')
        sections[name] = (start, length)
    return sections


def read_weights(pack):
    sections = pack_sections(pack)
    start, size = sections['dflash2']
    if hashlib.sha256(memoryview(pack)[start:start + size]).hexdigest() != DRAFT_SHA256:
        raise ValueError('DFlash2 section does not match the pinned RadixArk BF16 weights')
    meta_start, meta_size = sections['meta']
    config = json.loads(pack[meta_start:meta_start + meta_size])['dflash2']
    expected = (LAYERS, ROWS, Q_HEADS, KV_HEADS, HEAD_DIM, GROUP_WIDTH, 2048, True)
    actual = tuple(config[key] for key in ('layers', 'block', 'heads', 'kv_heads',
                                          'head_dim', 'conv_group', 'window', 'causal'))
    if config['format'] != 'safetensors' or actual != expected:
        raise ValueError('the oracle expects the pinned causal Qwen4 BF16 draft')

    def weight(name):
        tensor = config['tensors'][name]
        offset, length = tensor['offset'], tensor['bytes']
        elements = math.prod(tensor['shape'])
        if (tensor.get('type', 'BF16') != 'BF16' or offset < 0 or offset % 2
                or length != 2 * elements or offset + length > size):
            raise ValueError(f'invalid BF16 tensor {name}')
        return torch.frombuffer(pack, dtype=torch.bfloat16, count=elements,
                                offset=start + offset).reshape(tensor['shape']).float()

    return config, weight


def dump_tensor(dump, key, shape):
    bits = dump[key]
    if len(bits) != math.prod(shape):
        raise ValueError(f'invalid element count for {key}')
    return torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16).reshape(shape)


def fma(a, b, c):
    # Evaluate the sum of an FP32 product and addend before rounding back to FP32.
    return (a.double() * b.double() + c.double()).float()


def rms_norm(x, weight, eps, threads):
    # Basalt uses strided per-thread sums, a descending XOR tree within
    # each warp, and then adds warp totals in index order.
    width = x.shape[-1]
    partials = torch.zeros_like(x[..., :threads])
    for chunk in x.split(threads, dim=-1):
        partials = fma(chunk, chunk, partials)
    lanes = partials.reshape(*x.shape[:-1], threads // 32, 32)
    for offset in (16, 8, 4, 2, 1):
        lanes = lanes[..., :offset] + lanes[..., offset:]
    total = torch.zeros_like(lanes[..., 0, :])
    for warp in lanes.unbind(dim=-2):
        total += warp
    return x * torch.rsqrt(total / width + eps) * weight


def convolve(x, delta, base, group_width):
    coefficients = base + delta.repeat_interleave(group_width, dim=-1)
    result = coefficients[:, 0] * x
    result[1:] = fma(coefficients[1:, 1], x[:-1], result[1:])
    return result


def normalize_rotate(x, weight, positions, frequency, epsilon):
    x = x.reshape(x.shape[0], -1, HEAD_DIM)
    normalized = rms_norm(x, weight, epsilon, HEAD_DIM)
    angle = positions[:, None, None] * frequency
    cosine, sine = angle.cos(), angle.sin()
    first, second = normalized.chunk(2, dim=-1)
    return torch.cat((fma(-second, sine, first * cosine),
                      fma(first, sine, second * cosine)), dim=-1)


def gqa_one_chunk(q, k, v):
    # The fixture has one committed context key and one query per draft row.
    # All keys are in a single Basalt attention chunk (32 positions).
    group = q.shape[1] // k.shape[1]
    q = (q * (math.log2(math.e) / math.sqrt(q.shape[-1]))).half().float()
    k = k.half().float().repeat_interleave(group, dim=1)
    v = v.half().float().repeat_interleave(group, dim=1)
    scores = torch.einsum('rhd,shd->rhs', q, k)
    causal = torch.arange(k.shape[0])[None, None, :] <= torch.arange(1, q.shape[0] + 1)[:, None, None]
    scores = scores.masked_fill(~causal, -torch.inf)
    # PV receives the FP16 exponential terms. The denominator sums their FP32 values.
    exp_scores = (scores - scores.amax(dim=-1, keepdim=True)).exp2()
    numerator = torch.einsum('rhs,shd->rhd', exp_scores.half().float(), v)
    # Pad the one chunk and use the warp's descending XOR reduction order.
    denominator = F.pad(exp_scores, (0, 32 - k.shape[0]))
    for offset in (16, 8, 4, 2, 1):
        denominator = denominator[..., :offset] + denominator[..., offset:]
    return (numerator / denominator).flatten(1).bfloat16()


def compare(value, observed):
    # Match the BF16 format of the archived dump at reporting boundaries.
    value = value.bfloat16().float()
    observed = observed.float()
    difference = value - observed
    norm = torch.linalg.vector_norm(observed).clamp_min(1e-30)
    return {
        'relative_l2': float(torch.linalg.vector_norm(difference) / norm),
        'max_abs': float(difference.abs().max()),
        'rms': float(difference.square().mean().sqrt()),
    }


@torch.inference_mode()
def evaluate(pack, dump):
    config, weight = read_weights(pack)
    features = dump_tensor(dump, 'features', (1, LAYERS * HIDDEN))
    anchor = dump_tensor(dump, 'anchor_embedding', (1, HIDDEN))
    mask = dump_tensor(dump, 'mask_embedding', (1, HIDDEN))
    observed_norms = dump_tensor(dump, 'layer_norms', (LAYERS, ROWS, HIDDEN))
    observed_stages = dump_tensor(dump, 'first_layer_stages', (len(STAGES), ROWS, HIDDEN))
    all_stages = dump_tensor(dump, 'all_layer_stages', (LAYERS, len(STAGES), ROWS, HIDDEN)) if 'all_layer_stages' in dump else None

    def project(x, name):
        return F.linear(x.bfloat16().float(), weight(name))

    def norm(x, name):
        return rms_norm(x, weight(name), config['eps'], 512)

    def prepare_conv(normalized, prefix):
        delta = project(normalized, prefix + '.kernel_projection.weight')
        delta = delta.reshape(ROWS, 2, 2, HIDDEN // GROUP_WIDTH)
        base = weight(prefix + '.base_kernel')
        return convolve(normalized, delta[:, 0], base[0], GROUP_WIDTH), delta[:, 1], base[1]

    def rotate(x, positions, name):
        return normalize_rotate(x, weight(name), positions, frequency, config['eps'])

    frequency = torch.tensor([config['rope_theta'] ** (-2.0 * i / HEAD_DIM)
                              for i in range(HEAD_DIM // 2)], dtype=torch.float32)
    positions = torch.arange(1, ROWS + 1, dtype=torch.float32)
    context_pos = torch.zeros(1, dtype=torch.float32)
    context = norm(project(features, 'fc.weight'), 'hidden_norm.weight')
    residual = torch.cat((anchor, mask.expand(ROWS - 1, -1))).float()
    normalized = norm(residual, 'layers.0.input_layernorm.weight')
    stages, layers, layer_stages = [], [], []
    for layer in range(LAYERS):
        prefix = f'layers.{layer}.'
        att, mlp = prefix + 'self_attn.', prefix + 'mlp.'
        attention_rms = normalized
        x, delta, base = prepare_conv(normalized, prefix + 'attention_conv')
        q_projection = project(x, att + 'q_proj.weight')
        q = rotate(q_projection, positions, att + 'q_norm.weight')
        k = rotate(project(x, att + 'k_proj.weight'), positions, att + 'k_norm.weight')
        v = project(x, att + 'v_proj.weight').reshape(ROWS, KV_HEADS, HEAD_DIM)
        ck = rotate(project(context, att + 'k_proj.weight'), context_pos, att + 'k_norm.weight')
        cv = project(context, att + 'v_proj.weight').reshape(1, KV_HEADS, HEAD_DIM)
        attention = gqa_one_chunk(q, torch.cat((ck, k)), torch.cat((cv, v)))
        residual += convolve(project(attention, att + 'o_proj.weight'), delta, base, GROUP_WIDTH)
        post_rms = norm(residual, prefix + 'post_attention_layernorm.weight')
        x_mlp, delta, base = prepare_conv(post_rms, prefix + 'mlp_conv')
        gate, up = project(x_mlp, mlp + 'gate_proj.weight'), project(x_mlp, mlp + 'up_proj.weight')
        down = project(gate / (1 + (-gate).exp()) * up, mlp + 'down_proj.weight')
        residual += convolve(down, delta, base, GROUP_WIDTH)
        next_norm = 'norm.weight' if layer == LAYERS - 1 else f'layers.{layer + 1}.input_layernorm.weight'
        normalized = norm(residual, next_norm)
        states = (attention_rms, x, q_projection, attention, post_rms, x_mlp, down, normalized)
        if all_stages is not None:
            layer_stages.append({'layer': layer, 'stages': [
                {'stage': idx, 'name': STAGES[idx], **compare(state, all_stages[layer, idx])}
                for idx, state in enumerate(states)]})
        if layer == 0:
            stages = [{'stage': idx, 'name': STAGES[idx], **compare(state, observed_stages[idx])}
                      for idx, state in enumerate(states)]
        layers.append({'layer': layer, **compare(normalized, observed_norms[layer])})
    return {
        'reference': 'PyTorch CPU emulation of the pinned Basalt BF16-weight draft',
        'basalt_commit': BASALT_COMMIT,
        'draft_sha256': DRAFT_SHA256,
        'torch': torch.__version__,
        'reference_scope': 'one committed row, five layer norms, no vocabulary logits',
        'approximations': [
            'The F023C dump provides already-rounded BF16 embeddings. Basalt gathers FP32 embeddings.',
            'The CPU matmul and transcendental implementations differ from CUDA MMA, rsqrtf, sincosf and exp2f.',
            'The final layer norm includes the anchor for comparison with the dump. Basalt emits seven candidate rows.',
        ],
        'predeclared_relative_l2_limit': L2_LIMIT,
        'first_layer_stages': stages,
        'layers': layers,
        'all_layer_stages': layer_stages,
        'pass': all(result['relative_l2'] <= L2_LIMIT for result in layers),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack', type=Path)
    parser.add_argument('dump', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    torch.set_num_threads(8)
    _, marker, payload = args.dump.read_text().partition(DUMP_MARKER)
    if not marker:
        parser.error('missing real-activation dump')
    dump, _ = json.JSONDecoder().raw_decode(payload)
    # ACCESS_COPY presents a writable buffer to PyTorch while keeping the pack read-only.
    with args.pack.open('rb') as model, mmap.mmap(model.fileno(), 0, access=mmap.ACCESS_COPY) as pack:
        result = evaluate(pack, dump)
    evidence = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open('x') as output:
        output.write(evidence + '\n')
    print(json.dumps(result, allow_nan=False))
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
