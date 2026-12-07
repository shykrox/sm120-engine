"""Verify the pinned BF16 DFlash2 section without extracting model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

EXPECTED_SHA = '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'
REVISION = 'cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('pack', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
if a.output.exists():
    p.error('output must not already exist')
size = a.pack.stat().st_size
with a.pack.open('rb') as f:
    header = f.read(64)
    if len(header) != 64 or header[:8] != b'BASALTMF':
        raise ValueError('invalid Basalt header')
    version, count = struct.unpack_from('<II', header, 8)
    if version != 2 or count > (65536-64)//128:
        raise ValueError('unsupported Basalt section table')
    found = []
    for _ in range(count):
        entry = f.read(128)
        if len(entry) != 128:
            raise ValueError('truncated section table')
        name = entry[:64].split(b'\0')[0]
        if name == b'dflash2':
            offset, length = struct.unpack_from('<QQ', entry, 64)
            found.append((offset, length, entry[80:112].hex()))
    if len(found) != 1:
        raise ValueError('expected exactly one DFlash2 section')
    offset, length, stored_sha = found[0]
    if offset > size or length > size-offset or length < 8:
        raise ValueError('invalid section bounds')
    f.seek(offset)
    digest = hashlib.sha256()
    remaining = length
    while remaining:
        chunk = f.read(min(4*1024*1024, remaining))
        if not chunk:
            raise ValueError('truncated section')
        digest.update(chunk)
        remaining -= len(chunk)
    sha = digest.hexdigest()
    if sha != stored_sha or sha != EXPECTED_SHA:
        raise ValueError('section does not match pinned RadixArk checkpoint')
    f.seek(offset)
    header_bytes = struct.unpack('<Q', f.read(8))[0]
    if header_bytes > min(length-8, 100000000):
        raise ValueError('invalid Safetensors header')
    tensors = json.loads(f.read(header_bytes))
    tensors.pop('__metadata__', None)
    result = {'source': 'https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2',
              'revision': REVISION, 'section_offset': offset, 'section_bytes': length,
              'sha256': sha, 'safetensors_header_bytes': header_bytes,
              'tensor_count': len(tensors), 'tensors': tensors}
a.output.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
