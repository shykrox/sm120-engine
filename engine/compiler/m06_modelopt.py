"""Compile the pinned NVIDIA Qwen3-8B ModelOpt checkpoint into sm120-p42."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time

from m05_nvfp4 import DTYPE_BYTES, SOURCES, SafeTensor, read_local
from packed_manifest import shapes

MAGIC = b'SM120P42'
HEADER = struct.Struct('<8sQQff')
FORMAT = 'sm120-p42'
RUNTIME_FILES = ('config.json', 'hf_quant_config.json', 'tokenizer.json', 'tokenizer_config.json')
DENSE = 'dense.safetensors'
MIN_FREE = 24 * 1024**3


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def record(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected regular file: {path.name}')
    return {'size': path.stat().st_size, 'sha256': digest(path)}


def source_pin():
    return json.loads(SOURCES.read_text())['nvidia']


def fetch(directory, pin):
    directory.mkdir(exist_ok=True)
    files = pin['files']
    needed = sum(info['size'] for name, info in files.items() if not (directory / name).exists())
    if shutil.disk_usage(directory).free < needed + MIN_FREE:
        raise ValueError('Insufficient space for source checkpoint and 24 GiB free margin')
    for name, info in files.items():
        target = directory / name
        if target.is_file():
            if record(target) != {key: info[key] for key in ('sha256', 'size')}:
                raise ValueError(f'Source hash mismatch: {name}')
            continue
        partial = directory / (name + '.partial')
        if partial.is_symlink() or target.is_symlink():
            raise ValueError(f'Unexpected checkpoint symlink: {name}')
        if not partial.is_file() or partial.stat().st_size < info['size']:
            url = f'https://huggingface.co/{pin["repo"]}/resolve/{pin["revision"]}/{name}?download=true'
            subprocess.run(['curl', '-fsSL', '--retry', '2', '--connect-timeout', '15',
                            '--max-time', '1800', '--continue-at', '-', '--output', str(partial), url],
                           check=True)
        if record(partial) != {key: info[key] for key in ('sha256', 'size')}:
            raise ValueError(f'Source hash mismatch: {name}')
        partial.rename(target)


class Source:
    def __init__(self, path, pin):
        self.path = path
        self.tensors = {}
        for name, info in pin['files'].items():
            if record(path / name) != {key: info[key] for key in ('sha256', 'size')}:
                raise ValueError(f'Source hash mismatch: {name}')
        index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
        for name in sorted(set(index.values())):
            if name not in pin['files'] or not name.endswith('.safetensors'):
                raise ValueError(f'Unexpected shard: {name}')
            file = path / name
            shard = SafeTensor(lambda start, count, file=file: read_local(file, start, count),
                               file.stat().st_size)
            tensors = {key: value for key, value in shard.header.items() if key != '__metadata__'}
            ranges = sorted(v['data_offsets'] for v in tensors.values())
            if (not ranges or ranges[0][0] != 0 or ranges[-1][1] != shard.data_size or
                    any(prev[1] != after[0] for prev, after in zip(ranges, ranges[1:]))):
                raise ValueError(f'Shard data ranges do not cover {name}')
            for key in tensors:
                if index.get(key) != name or key in self.tensors:
                    raise ValueError(f'Index mismatch: {key}')
                self.tensors[key] = shard
        if self.tensors.keys() != index.keys():
            raise ValueError('Incomplete ModelOpt tensor index')

    def read(self, name, dtype, shape, first=0, count=None):
        return self.tensors[name].slice(name, dtype, shape, first,
                                        count if count is not None else (shape[0] if shape else 1))


def model_shapes(config):
    projections = {name: (n, k) for name, n, k in shapes(config) if name != 'lm_head.weight'}
    hidden = config['hidden_size']
    dense = {
        'model.embed_tokens.weight': (config['vocab_size'], hidden),
        'model.norm.weight': (hidden,),
        'lm_head.weight': (config['vocab_size'], hidden),
    }
    kv = []
    for layer in range(config['num_hidden_layers']):
        prefix = f'model.layers.{layer}.'
        for suffix in ('input_layernorm.weight', 'post_attention_layernorm.weight'):
            dense[prefix + suffix] = (hidden,)
        for suffix in ('self_attn.q_norm.weight', 'self_attn.k_norm.weight'):
            dense[prefix + suffix] = (config['head_dim'],)
        kv.extend((prefix + 'self_attn.k_proj.k_scale', prefix + 'self_attn.v_proj.v_scale'))
    return projections, dense, kv


def swizzle_scales(scales, rows, width):
    groups = width // 16
    tile_bytes = (width // 64) * 512
    output = bytearray(((rows + 127) // 128) * tile_bytes)
    for row in range(rows):
        base = (row // 128) * tile_bytes + (row % 32) * 16 + (row % 128 // 32) * 4
        for offset in range(4):
            start = base + offset
            output[start:start + tile_bytes:512] = scales[row * groups + offset:(row + 1) * groups:4]
    return output


def positive_scale(raw):
    scale, = struct.unpack('<f', raw)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Expected a positive finite F32 ModelOpt scale')
    return scale


def emit_projection(path, rows, width, nibbles, scales, weight_scale, input_scale):
    if (rows <= 0 or width <= 0 or rows % 64 or width % 64 or
            len(nibbles) != rows * width // 2 or len(scales) != rows * width // 16 or
            max(scales) >= 127):
        raise ValueError(f'Invalid quantized weight shape or scale code: {path.name}')
    w_scale, a_scale = positive_scale(weight_scale), positive_scale(input_scale)
    with path.open('xb') as stream:
        stream.write(HEADER.pack(MAGIC, rows, width, w_scale, a_scale))
        stream.write(nibbles)
        stream.write(swizzle_scales(scales, rows, width))
    return {'shape': [rows, width], 'weight_scale_2': w_scale, 'input_scale': a_scale,
            'source_nibbles_sha256': hashlib.sha256(nibbles).hexdigest(),
            'source_e4m3_sha256': hashlib.sha256(scales).hexdigest()}


def dense_header(shapes):
    header = {'__metadata__': {'format': 'pt'}}
    offset = 0
    for name, shape in shapes.items():
        end = offset + math.prod(shape) * DTYPE_BYTES['BF16']
        header[name] = {'shape': list(shape), 'dtype': 'BF16', 'data_offsets': [offset, end]}
        offset = end
    raw = json.dumps(header, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw, offset


def emit_dense(source, path, shapes, header):
    evidence = {}
    with path.open('xb') as stream:
        stream.write(header)
        for name, shape in shapes.items():
            checksum = hashlib.sha256()
            rows_per_read = max(1, (4 * 1024**2) // (math.prod(shape[1:]) * 2))
            for first in range(0, shape[0], rows_per_read):
                data = source.read(name, 'BF16', shape, first, min(rows_per_read, shape[0] - first))
                stream.write(data)
                checksum.update(data)
            evidence[name] = {'dtype': 'BF16', 'shape': list(shape), 'sha256': checksum.hexdigest()}
    return evidence


def manifest_identity(pin):
    return {'format': FORMAT, 'source': pin,
            'activation': 'static ModelOpt F32 global multiplier; dynamic E4M3 per K16; E2M1',
            'head': 'BF16 source weights; FP32 reference projection',
            'kv': {'source': 'FP8', 'runtime': 'FP32'}}


def compile_model(source_path, dest, pin):
    source = Source(source_path, pin)
    config = json.loads((source.path / 'config.json').read_text())
    quant = json.loads((source.path / 'hf_quant_config.json').read_text())['quantization']
    if (config['model_type'] != 'qwen3' or config['quantization_config']['quant_method'] != 'modelopt' or
            quant != {'quant_algo': 'NVFP4', 'kv_cache_quant_algo': 'FP8',
                      'group_size': 16, 'exclude_modules': ['lm_head']}):
        raise ValueError('Unsupported NVIDIA checkpoint configuration')
    projections, dense, kv = model_shapes(config)
    expected = set(dense) | set(kv)
    for name in projections:
        expected.update((name, name + '_scale', name + '_scale_2', name.removesuffix('weight') + 'input_scale'))
    if source.tensors.keys() != expected:
        raise ValueError('Unexpected or missing ModelOpt tensors')
    header, dense_bytes = dense_header(dense)
    needed = (sum(HEADER.size + rows * width // 2 + ((rows + 127) // 128) * (width // 64) * 512
                  for rows, width in projections.values()) + len(header) + dense_bytes +
              sum(pin['files'][name]['size'] for name in RUNTIME_FILES) + 1024**2)
    free_before = shutil.disk_usage(dest.parent).free
    if free_before < needed + MIN_FREE:
        raise ValueError('Insufficient space for compiled checkpoint and 24 GiB free margin')
    dest.mkdir()
    start = time.monotonic()
    for name in RUNTIME_FILES:
        shutil.copyfile(source.path / name, dest / name)
    details = {}
    for name, (rows, width) in projections.items():
        details[name] = emit_projection(
            dest / (name + '.p4'), rows, width,
            source.read(name, 'U8', (rows, width // 2)),
            source.read(name + '_scale', 'F8_E4M3', (rows, width // 16)),
            source.read(name + '_scale_2', 'F32', ()),
            source.read(name.removesuffix('weight') + 'input_scale', 'F32', ()),
        )
    dense_details = emit_dense(source, dest / DENSE, dense, header)
    kv_scales = {name: positive_scale(source.read(name, 'F32', ())) for name in kv}
    outputs = {path.name: record(path) for path in sorted(dest.iterdir())}
    manifest = manifest_identity(pin) | {'files': outputs, 'projections': details,
                                         'dense_tensors': dense_details, 'kv_scales': kv_scales}
    with (dest / 'manifest.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return {'format': FORMAT, 'projection_count': len(details), 'bf16_tensor_count': len(dense_details),
            'bytes': sum(info['size'] for info in outputs.values()) + (dest / 'manifest.json').stat().st_size,
            'free_before': free_before, 'free_after': shutil.disk_usage(dest).free,
            'seconds': time.monotonic() - start}


def verify(directory, pin):
    start = time.monotonic()
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_text())
    if any(manifest.get(key) != value for key, value in manifest_identity(pin).items()):
        raise ValueError('Compiled ModelOpt manifest identity mismatch')
    for name in RUNTIME_FILES:
        info = pin['files'][name]
        if record(directory / name) != {key: info[key] for key in ('sha256', 'size')}:
            raise ValueError(f'Pinned ModelOpt metadata changed: {name}')
    projections, dense, kv = model_shapes(json.loads((directory / 'config.json').read_text()))
    expected = {name + '.p4' for name in projections} | set(RUNTIME_FILES) | {DENSE}
    if (manifest['files'].keys() != expected or manifest['projections'].keys() != projections.keys() or
            manifest['dense_tensors'].keys() != dense.keys() or manifest['kv_scales'].keys() != set(kv) or
            {entry.name for entry in directory.iterdir()} != expected | {path.name}):
        raise ValueError('Unexpected or missing files or tensors in ModelOpt artifact')
    for name in expected:
        if record(directory / name) != manifest['files'][name]:
            raise ValueError(f'Compiled ModelOpt file mismatch: {name}')
    for name, (rows, width) in projections.items():
        info = manifest['projections'][name]
        with (directory / (name + '.p4')).open('rb') as stream:
            raw = stream.read(HEADER.size)
        if raw != HEADER.pack(MAGIC, rows, width, info['weight_scale_2'], info['input_scale']):
            raise ValueError(f'ModelOpt tensor calibration mismatch: {name}')
    return {'format': FORMAT, 'source': pin['revision'], 'manifest_sha256': digest(path),
            'tensors': len(projections), 'kv': manifest['kv'], 'head': manifest['head'],
            'bytes': sum(info['size'] for info in manifest['files'].values()) + path.stat().st_size,
            'seconds': time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--fetch', type=Path, metavar='SOURCE')
    modes.add_argument('--verify', type=Path, metavar='ARTIFACT')
    modes.add_argument('--compile', type=Path, nargs=2, metavar=('SOURCE', 'ARTIFACT'))
    options = parser.parse_args()
    pin = source_pin()
    if options.fetch:
        fetch(options.fetch, pin)
    elif options.verify:
        print(json.dumps(verify(options.verify, pin)))
    else:
        print(json.dumps(compile_model(*options.compile, pin)))


if __name__ == '__main__':
    main()
