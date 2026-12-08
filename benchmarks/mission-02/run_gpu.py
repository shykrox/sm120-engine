#!/usr/bin/env python3
"""Compile separately and run one Mission 02 GPU experiment under a production preflight."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'benchmarks' / 'mission-02'
RESULTS = ROOT / 'experiments' / 'mission-02'
IMAGE = '711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60'
PHYSICAL_LINKS = ('0000:01:00.0', '0000:03:00.0')
SERVICES = ('ai-lan', 'comfyui', 'gpustack', 'opencode-ai')
GPU_QUERY = ('index,uuid,pci.bus_id,name,driver_version,memory.used,memory.free,utilization.gpu,'
             'clocks.sm,clocks.mem,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current')
QUEUE = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=8).strip()


def queue_state():
    with QUEUE.open('http://127.0.0.1:8188/queue', timeout=2) as response:
        state = json.load(response)
    return {key: len(state[key]) for key in ('queue_running', 'queue_pending')}


def sample():
    apps = command('nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory', '--format=csv,noheader,nounits')
    return {
        'utc': datetime.now(timezone.utc).isoformat(),
        'gpu': list(csv.DictReader(io.StringIO(command('nvidia-smi', f'--query-gpu={GPU_QUERY}',
                                                        '--format=csv,nounits')), skipinitialspace=True)),
        'compute': list(csv.reader(io.StringIO(apps), skipinitialspace=True)),
        'comfyui': queue_state(),
        'links': {pci: {name: (Path(f'/sys/bus/pci/devices/{pci}') / name).read_text().strip()
                         for name in ('current_link_speed', 'current_link_width')} for pci in PHYSICAL_LINKS},
    }


def pid_in_container(pid, name):
    try:
        cgroup = Path(f'/proc/{pid}/cgroup').read_text()
    except FileNotFoundError:
        return True
    if 'libpod-' not in cgroup:
        return False
    try:
        container_id = command('podman', 'container', 'inspect', '--format', '{{.Id}}', name)
    except subprocess.CalledProcessError:
        return False
    return bool(container_id and container_id in cgroup)


def safety_issue(state, comfy_pid, running_container=None):
    if any(state['comfyui'].values()):
        return 'ComfyUI has queued or running work'
    for process in state['compute']:
        pid = process[0]
        if pid != comfy_pid and not (running_container and pid.isdecimal() and pid_in_container(pid, running_container)):
            return f'unrelated CUDA process PID {pid}'
    if not running_container and any(int(gpu['utilization.gpu [%]']) != 0 for gpu in state['gpu']):
        return 'nonzero GPU utilization before launch'
    return None


def container_args(name, temporary, with_gpu):
    return [
        'podman', 'run', '--name', name, '--rm', '--pull=never', '--network=none', '--read-only',
        '--cap-drop=ALL', '--security-opt=no-new-privileges',
        *(('--device', 'nvidia.com/gpu=all') if with_gpu else ('--env', 'NVIDIA_VISIBLE_DEVICES=void')),
        '--env', 'TMPDIR=/work', '--volume', f'{temporary}:/work:Z', '--workdir', '/work',
    ]


def remove_own_container(name):
    if subprocess.run(['podman', 'container', 'exists', name], check=False).returncode == 0:
        subprocess.run(['podman', 'stop', '-t', '2', name], check=False, timeout=12)
    return subprocess.run(['podman', 'container', 'exists', name], check=False).returncode == 1


def build(source, source_contents, dependencies, libs, temporary, name, artifact):
    staged = temporary / source.name
    staged.write_bytes(source_contents)
    for path, contents in dependencies.items():
        (temporary / path.name).write_bytes(contents)
    args = [*container_args(name, temporary, False), '--entrypoint', '/bin/sh', IMAGE, '-ec',
            'nvcc --version; nvcc "$@"; cuobjdump -sass benchmark > benchmark.sass', 'build',
            '-std=c++17', '-O3', '-lineinfo', '--generate-code=arch=compute_120a,code=sm_120a',
            source.name, '-o', 'benchmark', *libs]
    with (artifact / 'build.log').open('w') as stream:
        print(json.dumps(args), file=stream, flush=True)
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False, timeout=90)
    if result.returncode:
        raise RuntimeError(f'build failed with exit {result.returncode}')
    selected = (temporary / 'benchmark.sass').read_text().splitlines()
    selected = [line for line in selected if any(word in line for word in ('Function :', 'OMMA', 'HMMA', 'UTMALDG'))]
    (artifact / 'sass-excerpt.txt').write_text('\n'.join(selected) + '\n')


def run_experiment(options, forwarded, source, artifact):
    comfy_pid = command('systemctl', 'show', '-p', 'MainPID', '--value', 'comfyui')
    source_contents = source.read_bytes()
    dependencies = ({ROOT / 'engine/common/splitmix64.hpp':
                     (ROOT / 'engine/common/splitmix64.hpp').read_bytes()}
                    if source.name == 'p2p.cu' else {})
    metadata = {
        'git_head': command('git', 'rev-parse', 'HEAD'),
        'source': str(source.relative_to(ROOT)), 'source_sha256': hashlib.sha256(source_contents).hexdigest(),
        'utc': datetime.now(timezone.utc).isoformat(), 'args': forwarded, 'image_id': IMAGE,
        'image_digest': command('podman', 'image', 'inspect', '--format', '{{.Digest}}', IMAGE),
        'kernel': command('uname', '-r'), 'services_before': services(), 'samples': [],
        'dependencies': {str(p.relative_to(ROOT)): hashlib.sha256(data).hexdigest()
                         for p, data in dependencies.items()},
    }
    committed = subprocess.run(['git', 'show', f"{metadata['git_head']}:{metadata['source']}"],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    metadata['git_source_matches'] = (committed.returncode == 0 and
                                      hashlib.sha256(committed.stdout).hexdigest() == metadata['source_sha256'])
    if not metadata['git_source_matches']:
        snapshot = artifact / 'source-snapshot.cu'
        snapshot.write_bytes(source_contents)
        metadata['source_snapshot'] = snapshot.name
    for path, contents in dependencies.items():
        relative = str(path.relative_to(ROOT))
        committed_dependency = subprocess.run(['git', 'show', f"{metadata['git_head']}:{relative}"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        if committed_dependency.returncode or committed_dependency.stdout != contents:
            (artifact / (path.name + '.snapshot')).write_bytes(contents)
    token = uuid.uuid4().hex[:12]
    build_name, run_name = f'm02-build-{token}', f'm02-run-{token}'
    try:
        workdir = tempfile.mkdtemp(prefix=f'm02-{token}.', dir='/dev/shm')
        try:
            metadata['temporary'] = workdir
            metadata['container_names'] = [build_name, run_name]
            temporary = Path(workdir)
            try:
                build(source, source_contents, dependencies, options.library, temporary, build_name, artifact)
                for _ in range(3):
                    state = sample()
                    metadata['samples'].append({'phase': 'preflight', **state})
                    issue = safety_issue(state, comfy_pid)
                    if issue:
                        metadata.update(status='deferred', issue=issue)
                        return 2
                    time.sleep(0.35)
                runtime_environment = []
                if '-lnccl' in options.library:
                    runtime_environment += ['--env', 'NCCL_DEBUG=INFO', '--env', 'NCCL_DEBUG_FILE=/work/nccl.log',
                                            '--env', 'NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM']
                    if options.nccl_host:
                        runtime_environment += ['--env', 'NCCL_P2P_DISABLE=1']
                launch = ['--entrypoint', '/work/benchmark', IMAGE]
                if options.ncu:
                    launch = ['--entrypoint', '/usr/local/cuda/bin/ncu', IMAGE, '--csv', '--page', 'raw',
                              '--log-file', '/work/ncu.csv', '--kernel-name', 'regex:warp_mma',
                              '--launch-count', '1', '--launch-skip', '7', '--metrics',
                              'sm__cycles_elapsed.avg,sm__inst_executed_pipe_tensor.sum', '/work/benchmark']
                args = [*container_args(run_name, temporary, True), *runtime_environment, *launch, *forwarded]
                metadata['run_command'] = args
                with (artifact / 'stdout.csv').open('w') as out, (artifact / 'stderr.log').open('w') as err:
                    with subprocess.Popen(args, stdout=out, stderr=err) as process:
                        deadline = time.monotonic() + options.timeout
                        try:
                            while process.poll() is None:
                                state = sample()
                                metadata['samples'].append({'phase': 'during', **state})
                                issue = safety_issue(state, comfy_pid, run_name)
                                if issue or time.monotonic() > deadline:
                                    metadata.update(status='interrupted', issue=issue or 'experiment time budget exceeded')
                                    remove_own_container(run_name)
                                    if process.poll() is None:
                                        process.terminate()
                                    process.wait(timeout=8)
                                    return 2
                                time.sleep(0.25)
                        finally:
                            if process.poll() is None:
                                remove_own_container(run_name)
                                process.terminate()
                        metadata['returncode'] = process.returncode
                metadata['samples'].append({'phase': 'postflight', **sample()})
                metadata['status'] = 'ran' if metadata['returncode'] == 0 else 'run_error'
                return int(metadata['returncode'] != 0)
            finally:
                metadata['containers_removed'] = {name: remove_own_container(name) for name in (build_name, run_name)}
                if not all(metadata['containers_removed'].values()):
                    raise RuntimeError('Own temporary container did not stop')
                for log_name in ('nccl.log', 'ncu.csv'):
                    if (temporary / log_name).is_file():
                        (artifact / log_name).write_bytes((temporary / log_name).read_bytes())
        finally:
            if all(metadata.get('containers_removed', {}).values()):
                cleanup(temporary, source.name)
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, ValueError) as error:
        metadata.update(status='error', issue=str(error))
        return 2
    finally:
        metadata['temporary_removed'] = not Path(metadata.get('temporary', '/')).exists()
        metadata['services_after'] = services()
        (artifact / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')


def services():
    return command('systemctl', 'show', '-p', 'Id', '-p', 'MainPID', '-p', 'ActiveState',
                   '-p', 'ActiveEnterTimestampMonotonic', *SERVICES)


def cleanup(directory, source_name):
    entries = list(directory.iterdir())
    if entries and subprocess.run(['fuser', str(directory), *map(str, entries)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError(f'temporary work is still in use: {directory}')
    expected = {source_name, 'benchmark', 'benchmark.sass', 'nccl.log', 'ncu.csv'}
    if source_name == 'p2p.cu':
        expected.add('splitmix64.hpp')
    if any(not entry.is_file() or entry.is_symlink() or entry.name not in expected for entry in entries):
        raise RuntimeError(f'preserving temporary work with unexpected files: {directory}')
    for entry in entries:
        entry.unlink()
    directory.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('name')
    parser.add_argument('--library', choices=['-lcublasLt', '-lcublas', '-lnccl'], action='append', default=[])
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--nccl-host', action='store_true', help='disable peer transport in this NCCL experiment only')
    parser.add_argument('--ncu', action='store_true', help='profile one warp_mma launch with untouched driver permissions')
    argv = sys.argv[1:]
    split = argv.index('--') if '--' in argv else len(argv)
    options = parser.parse_args(argv[:split])
    forwarded = argv[split+1:]
    if options.preflight_only:
        state = sample()
        issue = safety_issue(state, command('systemctl', 'show', '-p', 'MainPID', '--value', 'comfyui'))
        print(json.dumps({'issue': issue, **state}))
        return int(issue is not None)
    source = SOURCE / options.source
    if source.resolve().parent != SOURCE or source.suffix != '.cu' or not source.is_file():
        parser.error('source must name a .cu file in benchmarks/mission-02')
    if not options.name.replace('-', '').isalnum() or not (0 < options.timeout <= 120):
        parser.error('use an alphanumeric run name with hyphens and a timeout in (0, 120]')
    artifact = RESULTS / options.name
    directory = os.open(RESULTS, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        artifact.mkdir()
        return run_experiment(options, forwarded, source, artifact)
    finally:
        os.close(directory)


if __name__ == '__main__':
    raise SystemExit(main())
