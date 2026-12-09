"""Run one guarded, pack-backed F024D QSA+GDN TP2 or historical greedy comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmarks/mission-06'))
from run_sglang import guard, run_guarded


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('pack', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('--context', type=int, required=True)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--qsa-layers', default='0', choices=('0', '1', '10', 'all'),
                   help='first N QSA layers to run on TP2 (0 = historical fallback)')
    p.add_argument('--gdn-layers', default='0', choices=('0', '1', '10', '20', '30', 'all'),
                   help='first N GDN layers to run on TP2 (0 = historical fallback)')
    p.add_argument('--experimental-tp2-graph', action='store_true',
                   help='opt-in experimental per-layer GDN TP2 sublayer CUDA graph (unqualified, GDN-only)')
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--profile-output', type=Path, help='new directory for an instrumented Nsight Systems trace')
    return p


def main():
    p = build_parser()
    a = p.parse_args()
    if a.context <= 0 or a.tokens <= 0 or a.manifest.exists() or a.timeout <= 0:
        p.error('positive dimensions and a new manifest are required')
    if a.experimental_tp2_graph and (a.gdn_layers == '0' or a.qsa_layers != '0'):
        p.error('--experimental-tp2-graph requires --gdn-layers != 0 and --qsa-layers == 0')
    binary, pack = a.binary.resolve(strict=True), a.pack.resolve(strict=True)
    pattern = (2229, 5631, 1725, 13)
    ids = [str(pattern[i % len(pattern)]) for i in range(a.context)]
    name = f'f024d-greedy-qsa{a.qsa_layers}-gdn{a.gdn_layers}-' + uuid4().hex[:8]
    profile_mount, entry, prefix = [], f'/binary/{binary.name}', []
    if a.profile_output:
        if a.profile_output.exists():
            p.error('profile output must be new')
        a.profile_output.mkdir(parents=True, mode=0o700)
        profile_mount = ['-v', f'{a.profile_output.resolve()}:/profile:rw,z']
        entry = '/opt/nvidia/nsight-compute/2026.4.0/host/target-linux-x64/nsys'
        prefix = ['profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none', '--export=sqlite',
                  '--stats=false', '--output=/profile/trace', f'/binary/{binary.name}']
    env_args = []
    if a.qsa_layers != '0':
        env_args += ['-e', f'SM120_F024D_QSA_TP2_LAYERS={a.qsa_layers}']
    if a.gdn_layers != '0':
        env_args += ['-e', f'SM120_F024C_GDN_TP2_LAYERS={a.gdn_layers}']
    if a.experimental_tp2_graph:
        env_args += ['-e', 'SM120_F024C_GDN_TP2_GRAPH=1']
    command = ['podman', 'run', '--rm', '--name', name, '--network=none', '--pull=never',
               '--read-only', '--cap-drop=ALL', '--device', 'nvidia.com/gpu=all',
               '-v', f'{binary.parent}:/binary:ro,z', '-v', f'{pack.parent}:/models:ro,z', *profile_mount,
               *env_args,
               '--entrypoint', entry, guard.IMAGE, *prefix,
               'generate-f009-head', f'/models/{pack.name}', str(a.tokens), *ids]
    rc = run_guarded(command, name, a.manifest.resolve(), timeout_seconds=a.timeout)
    result = json.loads(a.manifest.read_text())
    result['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    result['qsa_tp2_layers'] = a.qsa_layers
    result['gdn_tp2_layers'] = a.gdn_layers
    result['experimental_tp2_graph'] = a.experimental_tp2_graph
    a.manifest.write_text(json.dumps(result, indent=2) + '\n')
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
