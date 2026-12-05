"""Run the pinned Red Hat Qwen3-8B DFlash2 through the local SGLang image."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from uuid import uuid4

DRAFT_NAME = 'Qwen3-8B-DFLASH2'
DRAFT_REV = 'e1c737a13c34ba1e1f0f739e02af0bf082fe8080'
DRAFT_SHA = '1f09e73a47ed19c933848d6956ba41d99b233454cd29dd5f27c7d8cec59b4765'
CONFIG_GIT_BLOB = 'b843834caa3754d7972058220c5ab78e4968170f'
WEIGHT_BYTES = 2_339_155_168
IMAGE = '8aeb1595ac556c29bd9a7f40023341d07a0db6c52ce59faed394a1da6c80145c'
BASE_IDS = [155, 284, 220, 17]


def normalized_config(raw):
    if hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != CONFIG_GIT_BLOB:
        raise ValueError('Draft configuration differs from the pinned Red Hat blob')
    config = json.loads(raw)
    target = config['speculators_config']['verifier']
    proposal, = config['speculators_config']['proposal_methods']
    if (config['architectures'] != ['DFlash2DraftModel'] or target['name_or_path'] != 'Qwen/Qwen3-8B' or
            config['sample_from_anchor'] or not config['sliding_window_non_causal'] or
            proposal['proposal_type'] != 'greedy' or proposal['speculative_tokens'] != config['block_size'] - 1):
        raise ValueError('Unexpected DFlash2 architecture, verifier, or proposal contract')
    out = config['transformer_layer_config'] | {'architectures': config['architectures'],
                                              'dtype': config['dtype'], 'is_causal': False}
    out['dflash_config'] = {key: config[key] for key in (
        'block_size', 'mask_token_id', 'conv_group_size', 'conv_kernel_size', 'selector_rank', 'selector_top_k')}
    # Speculators indexes hidden-state boundaries; SGLang consumes zero-based layers.
    out['dflash_config']['target_layer_ids'] = [index - 1 for index in config['aux_hidden_state_layer_ids']]
    return out


def measure(engine, ids, count, speculative):
    sampling = {'temperature': 0, 'max_new_tokens': count, 'stop_token_ids': [151643, 151645]}
    start = perf_counter()
    previous = []
    events = []
    for item in engine.generate(input_ids=ids, sampling_params=sampling, stream=True):
        current = item['output_ids']
        if current[:len(previous)] != previous:
            raise ValueError('SGLang changed an already emitted token prefix')
        if len(current) > len(previous):
            events.append({'at_ms': (perf_counter() - start) * 1000, 'emitted_tokens': len(current) - len(previous)})
            previous = list(current)
    if not events or sum(event['emitted_tokens'] for event in events) != len(item['output_ids']):
        raise ValueError('SGLang token-event counts do not match the final sequence')
    metadata = item['meta_info']
    stats = {key: value for key, value in metadata.items() if key.startswith('spec_')}
    if speculative and stats.get('spec_verify_ct', 0) <= 0:
        raise ValueError('SGLang did not report a real DFlash2 verify step')
    if not speculative and stats:
        raise ValueError('Baseline produced speculative counters')
    return {'prompt_tokens': len(ids), 'generated_ids': previous, 'ttft_ms': events[0]['at_ms'],
            'elapsed_ms': events[-1]['at_ms'], 'request_elapsed_ms': (perf_counter() - start) * 1000,
            'events': events, 'speculative': stats}


def in_container(options):
    import sglang
    from transformers import AutoConfig, AutoTokenizer

    model = Path('/src/checkpoints/Qwen3-8B')
    draft = Path('/src/checkpoints') / DRAFT_NAME
    with tempfile.TemporaryDirectory(prefix='m06-dflash2-', dir='/dev/shm') as name:
        settings = {}
        mapped = None
        if not options.baseline:
            view = Path(name)
            if (draft / 'model.safetensors').stat().st_size != WEIGHT_BYTES:
                raise ValueError('Unexpected DFlash2 shard length')
            mapped = normalized_config((draft / 'config.json').read_bytes())
            (view / 'config.json').write_text(json.dumps(mapped))
            (view / 'model.safetensors').symlink_to(draft / 'model.safetensors')
            cfg = AutoConfig.from_pretrained(view, trust_remote_code=False, local_files_only=True)
            if cfg.architectures != ['DFlash2DraftModel']:
                raise ValueError('Transformers lost DFlash2 architecture')
            if options.config_only:
                from sglang.srt.speculative.dflash_utils import (
                    get_dflash_attention_sliding_window_size, parse_dflash_draft_config,
                )

                resolved = parse_dflash_draft_config(draft_hf_config=cfg)
                if (resolved.block_size != 8 or resolved.num_hidden_layers != 5 or
                        resolved.target_layer_ids != [1, 9, 17, 25, 33] or
                        (resolved.conv_kernel_size, resolved.conv_group_size) != (2, 16) or
                        (resolved.selector_rank, resolved.selector_top_k) != (256, 16) or
                        resolved.mask_token_id != 151669 or cfg.is_causal is not False or
                        get_dflash_attention_sliding_window_size(cfg) != 2047):
                    raise ValueError('SGLang changed the normalized DFlash2 configuration')
                print(json.dumps(mapped, indent=2), flush=True)
                return 0
            settings = {'speculative_algorithm': 'DFLASH', 'speculative_draft_model_path': str(view),
                        'speculative_num_draft_tokens': mapped['dflash_config']['block_size']}
            if options.draft_attention_backend:
                settings['speculative_draft_attention_backend'] = options.draft_attention_backend
        if options.prompt:
            tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False, local_files_only=True)
            prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': options.prompt}],
                                                    tokenize=True, add_generation_prompt=True,
                                                    enable_thinking=False, return_dict=False)]
        else:
            prompts = [(BASE_IDS * ((length + 3) // 4))[:length] for length in options.lengths]
        engine_class = sglang.Engine
        trace_arm = Path(name) / "trace-armed"
        if options.trace_proposal:
            from dflash2_trace import TRACE_ARM_ENV, run_scheduler_with_trace

            os.environ[TRACE_ARM_ENV] = str(trace_arm)

            class TraceEngine(sglang.Engine):
                run_scheduler_process_func = staticmethod(run_scheduler_with_trace)

            engine_class = TraceEngine
        start = perf_counter()
        engine = engine_class(model_path=str(model), tokenizer_path=str(model), tp_size=2, dtype='bfloat16',
                               trust_remote_code=False, kv_cache_dtype='bf16',
                               context_length=max(map(len, prompts)) + options.generate + 32,
                               mem_fraction_static=options.memory_fraction, max_running_requests=1,
                               disable_cuda_graph=True, disable_radix_cache=True,
                               disable_custom_all_reduce=True, stream_interval=1, log_level='warning', **settings)
        data = {'image': IMAGE, 'mode': 'baseline' if options.baseline else 'dflash2',
                'draft_revision': DRAFT_REV if mapped else None, 'draft_config': mapped,
                'load_seconds': perf_counter() - start, 'input_ids': prompts, 'trials': [],
                'trace_proposal': options.trace_proposal}
        try:
            engine.generate(input_ids=BASE_IDS, sampling_params={'temperature': 0, 'max_new_tokens': 2})
            if options.trace_proposal:
                trace_arm.touch(exist_ok=False)
            for ids in prompts:
                for _ in range(options.trials):
                    data['trials'].append(measure(engine, ids, options.generate, not options.baseline))
        finally:
            engine.shutdown()
        print('M06_DFLASH2_RESULT=' + json.dumps(data, allow_nan=False), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--config-only', action='store_true')
    parser.add_argument('--inside-container', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--lengths', nargs='+', type=int, default=[32])
    parser.add_argument('--prompt')
    parser.add_argument('--generate', type=int, default=24)
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--memory-fraction', type=float, default=0.75)
    parser.add_argument('--draft-attention-backend')
    parser.add_argument('--trace-proposal', action='store_true')
    options = parser.parse_args()
    if min(*options.lengths, options.trials, options.generate - 1) < 1:
        parser.error('Positive lengths and trial count and at least two generated tokens are required')
    if options.trace_proposal and (options.baseline or options.config_only):
        parser.error('--trace-proposal requires a DFlash2 request')
    if options.config_only and options.baseline:
        parser.error('--config-only requires a draft')
    if options.inside_container:
        return in_container(options)
    root = Path(__file__).resolve().parents[2]
    if options.config_only:
        print(json.dumps(normalized_config((root / 'engine/checkpoints' / DRAFT_NAME / 'config.json').read_bytes()),
                         indent=2), flush=True)
        return 0
    if options.manifest is None:
        parser.error('--manifest is required for GPU runs')
    from run_sglang import run_guarded
    name = 'm06-dflash2-' + uuid4().hex[:12]
    command = [
        'podman', 'run', '--rm', '--name', name, '--pull=never', '--network=none', '--read-only',
        '--cap-drop=ALL', '--security-opt=no-new-privileges', '--device', 'nvidia.com/gpu=all',
        '--memory=35g', '--shm-size=1g', '--tmpfs', '/tmp:rw,exec,size=1g',
        '--env', 'HOME=/tmp', '--env', 'HF_HUB_OFFLINE=1', '--env', 'TRANSFORMERS_OFFLINE=1',
        '--env', 'OMP_NUM_THREADS=4', '-v', f'{root / "engine"}:/src:ro,z',
        '-v', f'{root / "benchmarks/mission-06"}:/scripts:ro,z', '--entrypoint', '/opt/sglang/bin/python',
        IMAGE, '-B', '/scripts/dflash2_sglang.py', '--inside-container', *sys.argv[1:],
    ]
    if not options.baseline:
        with (root / 'engine/checkpoints' / DRAFT_NAME / 'model.safetensors').open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != DRAFT_SHA:
                raise ValueError('DFlash2 weights do not match the immutable pin')
    return run_guarded(command, name, options.manifest)


if __name__ == '__main__':
    raise SystemExit(main())
