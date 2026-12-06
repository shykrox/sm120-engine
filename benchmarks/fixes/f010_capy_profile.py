"""Profile the pinned CapyFlash server in an isolated, guarded container."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks/mission-06'))
from run_sglang import run_guarded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pack', type=Path)
    p.add_argument('nsys_root', type=Path, help='directory containing nsys symlink and target-linux-x64')
    p.add_argument('output', type=Path)
    p.add_argument('--prompt', default='Le calcul est causal. Le calcul est causal.')
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--graph-nodes', action='store_true', help='trace individual graph nodes; may perturb execution')
    p.add_argument('--no-graph', action='store_true', help='disable CUDA Graphs in the isolated CapyFlash server')
    p.add_argument('--forced-ids', type=Path, help='complete decimal token history including prompt')
    p.add_argument('--timeout', type=int, default=600)
    a = p.parse_args()
    pack, nsys = a.pack.resolve(strict=True), a.nsys_root.resolve(strict=True)
    if not (nsys / 'nsys').exists() or a.tokens < 1:
        p.error('invalid nsys root or token count')
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    forced = a.forced_ids.resolve(strict=True) if a.forced_ids else None
    if forced:
        (output / 'dump').mkdir()
    name = 'f010-capy-' + uuid4().hex[:8]
    image = 'a5f802e6a598882819d7cf72d3ce69e69fb7724042f6ed6146ce256ab877719c'
    manifest = output / 'manifest.json'
    capy = Path('/srv/ai/engines/capy-flash/v0.17.1')
    binary = capy / 'bin/ninfer-serve'
    rc = run_guarded([
        'podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never',
        '--device', 'nvidia.com/gpu=all',
        '-v', f'{capy}:/opt/capy:ro,z', '-v', f'{pack.parent}:/models:ro,z',
        '-v', f'{ROOT / "benchmarks/mission-11"}:/fixtures:ro,z',
        '-v', f'{ROOT / "benchmarks/fixes"}:/f010:ro,z',
        '-v', f'{nsys}:/opt/f010-nsys:ro,z', '-v', f'{output}:/results:rw,z',
        *(['-v', f'{forced}:/f010-ids:ro,z', '-e', 'NINFER_QWEN4_VALIDATION=1',
           '-e', 'NINFER_QWEN4_TFDUMP=/results/dump', '-e', 'NINFER_QWEN4_TFDUMP_FORCE=/f010-ids'] if forced else []),
        *(['-e', 'F010_NO_CUDA_GRAPH=1'] if a.no_graph else []),
        '-e', 'LD_LIBRARY_PATH=/opt/capy/lib', '--entrypoint', '/opt/f010-nsys/nsys', image,
        'profile', '--trace=cuda,nvtx,osrt', '--sample=none', '--cpuctxsw=none',
        *(['--cuda-graph-trace=node'] if a.graph_nodes else []),
        '--export=sqlite', '--stats=false', '--output=/results/capy',
        '/usr/bin/python3', '-B', '/f010/f010_capy_client.py', f'/models/{pack.name}', a.prompt, str(a.tokens),
    ], name, manifest, timeout_seconds=a.timeout)
    data = json.loads(manifest.read_text())
    data['capy_binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    data['nsys_version'] = '2026.4.0.0'
    manifest.write_text(json.dumps(data, indent=2) + '\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
