#!/usr/bin/env python3
"""Describe existing Qwen3 BF16 SafeTensors without copying weight data."""
import argparse
import hashlib
import json
import pathlib
import struct
import sys

MAX_HEADER = 100_000_000

def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out: raise ValueError(f'duplicate JSON key: {key}')
        out[key] = value
    return out

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def safe_path(root, filename):
    if not isinstance(filename, str) or pathlib.PurePath(filename).name != filename or filename in ('.', '..'):
        raise ValueError(f'invalid shard name: {filename!r}')
    path = (root / filename).resolve(strict=True)
    if path.parent != root: raise ValueError('shard escapes model directory')
    return path

def header(path):
    size = path.stat().st_size
    with path.open('rb') as f:
        raw = f.read(8)
        if len(raw) != 8: raise ValueError('truncated safetensors length')
        n, = struct.unpack('<Q', raw)
        if n > MAX_HEADER or n > size-8: raise ValueError('invalid safetensors header length')
        h = json.loads(f.read(n), object_pairs_hook=unique)
    if not isinstance(h, dict): raise ValueError('header must be object')
    tensors = {}; ranges = []
    for name, info in h.items():
        if name == '__metadata__': continue
        if not isinstance(info, dict) or info.get('dtype') != 'BF16': raise ValueError(f'{name}: BF16 required')
        shape, offsets = info.get('shape'), info.get('data_offsets')
        if not isinstance(shape,list) or any(type(x) is not int or x < 0 for x in shape): raise ValueError(f'{name}: invalid shape')
        if not isinstance(offsets,list) or len(offsets)!=2 or any(type(x) is not int or x < 0 for x in offsets): raise ValueError(f'{name}: invalid offsets')
        count=1
        for x in shape: count *= x
        a,b=offsets
        if b<a or b-a != count*2 or b > size-8-n: raise ValueError(f'{name}: invalid byte range')
        ranges.append((a,b)); tensors[name]={'dtype':'BF16','shape':shape,'offset':8+n+a,'nbytes':b-a}
    cursor=0
    for a,b in sorted(ranges):
        if a != cursor: raise ValueError('overlap or gap in safetensors payload')
        cursor=b
    if cursor != size-8-n: raise ValueError('unclaimed safetensors payload')
    return tensors

def compile_model(root):
    root=root.resolve(strict=True)
    config=read_json(root/'config.json')
    if config.get('model_type') != 'qwen3': raise ValueError('only qwen3 model_type supported')
    index=root/'model.safetensors.index.json'
    if index.exists():
        mapping=read_json(index).get('weight_map')
        if not isinstance(mapping,dict) or not mapping: raise ValueError('invalid weight_map')
        files=sorted(set(mapping.values()))
    else:
        files=sorted(p.name for p in root.glob('*.safetensors'))
        if len(files)!=1: raise ValueError('expected one safetensors file or an index')
        mapping=None
    shards=[]; tensors={}
    for filename in files:
        path=safe_path(root,filename); entries=header(path)
        for name, info in entries.items():
            if name in tensors: raise ValueError(f'duplicate tensor: {name}')
            if mapping is not None and mapping.get(name) != filename: raise ValueError(f'index mismatch: {name}')
            tensors[name]={'shard':filename, **info}
        shards.append({'path':filename, 'size':path.stat().st_size, 'sha256':sha(path)})
    if mapping is not None and set(mapping)!=set(tensors): raise ValueError('index coverage mismatch')
    return {'format':'sm120-reference-v1','source_directory':str(root), 'config':config, 'config_sha256':sha(root/'config.json'), 'index_sha256':sha(index) if index.exists() else None, 'shards':shards,'tensors':tensors}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('model',type=pathlib.Path); p.add_argument('--output',required=True,type=pathlib.Path); args=p.parse_args()
    try:
        manifest=compile_model(args.model)
        if args.output.exists(): raise ValueError('output already exists')
        with args.output.open('x',encoding='utf-8') as f: json.dump(manifest,f,indent=2,sort_keys=True); f.write('\n')
    except (OSError,ValueError,TypeError,KeyError) as e:
        print(f'compile: {e}',file=sys.stderr); return 1
    return 0
if __name__ == '__main__': sys.exit(main())
