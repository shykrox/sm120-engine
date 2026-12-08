#!/usr/bin/env python3
"""Run one bounded, subscription-only Antigravity delegation under an advisory lock."""
from datetime import datetime, timezone
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys

MODELS = {
    'neon-low': 'gemini-4-neon-low',
    'neon-medium': 'gemini-4-neon-medium',
    'neon-high': 'gemini-4-neon-high',
    'neon-xhigh': 'gemini-4-neon-xhigh',
    'hydrogen-low': 'gemini-4-hydrogen-low',
    'hydrogen-medium': 'gemini-4-hydrogen-medium',
    'hydrogen-high': 'gemini-4-hydrogen-high',
    'hydrogen-xhigh': 'gemini-4-hydrogen-xhigh',
}
BLOCKED_ENV = ('GEMINI_API_KEY', 'GOOGLE_API_KEY', 'AGY_ADC_AUTH', 'GOOGLE_CLOUD_PROJECT',
               'GOOGLE_CLOUD_QUOTA_PROJECT', 'GOOGLE_APPLICATION_CREDENTIALS',
               'GOOGLE_GEMINI_BASE_URL')
SETTINGS = {'modelProvider': '', 'useG1Credits': False, 'allowNonWorkspaceAccess': False,
            'enableTerminalSandbox': True, 'toolPermission': 'proceed-in-sandbox',
            'permissions': {'deny': ['read_file(/root/.gemini)', 'write_file(/root/.gemini)',
                                     'read_file(/root/.codex)', 'write_file(/root/.codex)',
                                     'read_file(/root/.ssh)', 'write_file(/root/.ssh)']}}

AGY_BIN = Path('/root/.local/bin/agy')
LOCK_STATE_DIR = Path('/root/.local/state/agy-codex')
GPU_GUARD_PATH = Path('/srv/ai/research/sm120-engine/experiments/mission-02')

QUOTA_PATTERNS = (
    'quota exhausted',
    'quota_exhausted',
    'quota exceeded',
    'insufficient quota',
    'out of quota',
    'resource_exhausted',
    'resource exhausted',
    'rate limit',
    'rate_limit',
    'rate-limit',
    'too many requests',
    'capacity exhausted',
    'model_capacity_exhausted',
    'no capacity',
    'usage limit reached',
    '429 too many',
    'http 429',
    'status 429',
    'error 429',
)
_QUOTA_RE = re.compile('|'.join(re.escape(p) for p in QUOTA_PATTERNS), re.IGNORECASE)


def _bound_str(value: object, max_len: int = 128) -> str:
    if value is None:
        return ''
    text = str(value).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len]


def _sanitize_usage(usage: object) -> dict:
    if not isinstance(usage, dict):
        return {}
    clean: dict[str, object] = {}
    for idx, (key, val) in enumerate(usage.items()):
        if idx >= 32:
            break
        k = _bound_str(key, 64)
        if not k:
            continue
        if isinstance(val, (bool, int, float)):
            clean[k] = val
        elif isinstance(val, str):
            clean[k] = _bound_str(val, 128)
    return clean


def _is_inside_git(path: Path) -> bool:
    for candidate in (path, *path.parents):
        git_marker = candidate / '.git'
        if git_marker.exists() or git_marker.is_symlink():
            return True
    return False


def validate_evidence_dir(evidence_dir: Path, workspace_root: Path, parser: argparse.ArgumentParser) -> Path:
    if not evidence_dir.is_absolute():
        parser.error('evidence-dir must be an absolute path')
    if evidence_dir in (Path('/'), Path('/root'), Path('/tmp'), Path('/var/tmp'), Path('/dev/shm')):
        parser.error('evidence-dir must be a dedicated private directory, not a shared or system root')
    if evidence_dir.is_symlink():
        parser.error('evidence-dir must not be a symlink')
    if _is_inside_git(evidence_dir) or _is_inside_git(evidence_dir.resolve(strict=False)):
        parser.error('evidence-dir must be outside any Git repository')
    resolved_candidate = evidence_dir.resolve(strict=False)
    if resolved_candidate == workspace_root or workspace_root in resolved_candidate.parents:
        parser.error('evidence-dir must be outside the workspace')

    if evidence_dir.exists() or evidence_dir.is_symlink():
        st = os.lstat(evidence_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            parser.error('evidence-dir must be a real directory')
        if st.st_uid != os.getuid():
            parser.error('evidence-dir must be owned by the caller')
        if stat.S_IMODE(st.st_mode) != 0o700:
            parser.error('evidence-dir must have mode 0700')
    else:
        evidence_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.chmod(evidence_dir, 0o700)
        st = os.lstat(evidence_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            parser.error('evidence-dir must be a real directory')
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o700:
            parser.error('evidence-dir failed private 0700 ownership verification')

    resolved = evidence_dir.resolve(strict=True)
    if _is_inside_git(resolved):
        parser.error('evidence-dir must be outside any Git repository')
    return resolved


def _write_private_evidence(path: Path, content: str | bytes | None) -> str:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        if content is None:
            data = b''
        elif isinstance(content, bytes):
            data = content
        else:
            data = content.encode('utf-8', errors='replace')
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)
    return str(path)


def _store_execution_evidence(evidence_dir: Path, stdout: str | bytes | None, stderr: str | bytes | None) -> dict[str, str]:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    exec_id = f'{stamp}-{os.getpid()}-{secrets.token_hex(6)}'
    stdout_path = _write_private_evidence(evidence_dir / f'{exec_id}.stdout.log', stdout)
    stderr_path = _write_private_evidence(evidence_dir / f'{exec_id}.stderr.log', stderr)
    return {'stdout_path': stdout_path, 'stderr_path': stderr_path}


def _detect_quota_exhaustion(output: dict | None, stdout: str, stderr: str) -> bool:
    if isinstance(output, dict):
        status = str(output.get('status', '')).strip().upper()
        if status in ('QUOTA_EXHAUSTED', 'RESOURCE_EXHAUSTED', 'RATE_LIMITED'):
            return True
        err_val = output.get('error')
        err_text = json.dumps(err_val) if isinstance(err_val, dict) else str(err_val or '')
        if _QUOTA_RE.search(err_text):
            return True
        for field in ('response', 'message'):
            val = output.get(field)
            if isinstance(val, str) and _QUOTA_RE.search(val):
                return True
    return bool(_QUOTA_RE.search(stderr) or _QUOTA_RE.search(stdout))


def _evaluate_tool_verification(output: dict, run_ok: bool) -> tuple[bool, str]:
    if not run_ok:
        return False, 'unverified'
    tool_records = None
    for key in ('tool_results', 'tool_calls', 'tools'):
        val = output.get(key)
        if isinstance(val, list) and val:
            tool_records = val
            break
    if not tool_records:
        return False, 'unverified'
    for record in tool_records:
        if not isinstance(record, dict):
            return False, 'unverified'
        if record.get('error'):
            return False, 'failed'
        rec_status = str(record.get('status', '')).strip().lower()
        if rec_status in ('error', 'failed', 'denied', 'blocked', 'timeout'):
            return False, 'failed'
        explicit_ok = (
            record.get('success') is True
            or record.get('verified') is True
            or rec_status in ('success', 'succeeded', 'ok', 'completed')
            or record.get('exit_code') == 0
        )
        if not explicit_ok:
            return False, 'unverified'
    return True, 'verified'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--task', required=True, help='Brief, non-secret task with file and test scope')
    parser.add_argument('--evidence-dir', required=True, type=Path,
                        help='Absolute private directory (0700, outside Git) for raw stdout/stderr logs')
    parser.add_argument('--conversation', help='Resume a previous conversation ID')
    parser.add_argument('--timeout', type=int, default=600, help='Maximum duration in seconds')
    args = parser.parse_args(argv)
    root = args.workspace.resolve(strict=True)
    if not root.is_dir() or root in (Path('/'), Path('/root'), Path('/srv'), Path('/srv/ai')):
        parser.error('workspace must be a specific authorized project directory')
    if root == Path('/dev/shm') or Path('/dev/shm') in root.parents:
        parser.error('agy 1.5.26 sandbox failed under /dev/shm on this host; use an authorized XFS workspace')
    if not 1 <= args.timeout <= 3600 or not args.task.strip():
        parser.error('task and timeout must be valid')
    if args.conversation is not None and not args.conversation.strip():
        parser.error('conversation must be non-empty when provided')
    evidence_dir = validate_evidence_dir(args.evidence_dir, root, parser)

    agy = AGY_BIN
    if not agy.is_file() or not os.access(agy, os.X_OK) or not shutil.which('bwrap'):
        parser.error('official agy or bubblewrap is unavailable')
    probe = subprocess.run(['bwrap', '--ro-bind', '/', '/', '--dev-bind', '/dev', '/dev',
                            '--proc', '/proc', '/usr/bin/true'], capture_output=True, timeout=10)
    if probe.returncode:
        parser.error('bubblewrap preflight failed; refusing unsandboxed delegation')
    state = LOCK_STATE_DIR
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.is_symlink() or state.stat().st_uid != os.getuid():
        parser.error('unsafe lock directory')
    os.chmod(state, 0o700)
    lock_path = state / 'delegation.lock'
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    session_meta = {
        'conversation_id': _bound_str(args.conversation, 128),
        'resumed': bool(args.conversation),
    }
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({
                'status': 'BLOCKED',
                'model': MODELS[args.model],
                'session': session_meta,
                'verified_tool_success': False,
                'tool_verification_status': 'unverified',
                'error': 'another Antigravity delegation holds the lock',
            }))
            return 2
        # Share the exact advisory lock used by the SM120 GPU campaign guard.
        # Uncooperative processes cannot be constrained by an advisory lock.
        guard_path = GPU_GUARD_PATH
        if not guard_path.is_dir():
            print(json.dumps({
                'status': 'BLOCKED',
                'model': MODELS[args.model],
                'session': session_meta,
                'verified_tool_success': False,
                'tool_verification_status': 'unverified',
                'error': 'shared GPU campaign guard unavailable',
            }))
            return 2
        gpu_fd = os.open(guard_path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            fcntl.flock(gpu_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(gpu_fd)
            print(json.dumps({
                'status': 'BLOCKED',
                'model': MODELS[args.model],
                'session': session_meta,
                'verified_tool_success': False,
                'tool_verification_status': 'unverified',
                'error': 'GPU campaign guard is held',
            }))
            return 2
        task = (f'Authorized workspace: {root}. Restrict edits to the specifically assigned files. '
                'Do not run GPU workloads, launch background processes, modify services or access credentials. '
                'Do not send messages or publish. Summarize changed files, tests, and unresolved issues.\n\n'
                + args.task)
        cmd = [str(agy), '-p', task, '--model', MODELS[args.model], '--mode', 'accept-edits', '--sandbox',
               '--settings', json.dumps(SETTINGS, separators=(',', ':')), '--output-format', 'json',
               '--print-timeout', f'{args.timeout}s']
        if args.conversation:
            cmd += ['--conversation', args.conversation]
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['NVIDIA_VISIBLE_DEVICES'] = 'void'
        for name in BLOCKED_ENV:
            env.pop(name, None)
        proc = subprocess.Popen(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=args.timeout + 15)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                out_tail, err_tail = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out_tail, err_tail = proc.communicate()
            raw_out = (exc.stdout or '') + (out_tail or '') if isinstance(exc.stdout, str) else (out_tail or '')
            raw_err = (exc.stderr or '') + (err_tail or '') if isinstance(exc.stderr, str) else (err_tail or '')
            evidence = _store_execution_evidence(evidence_dir, raw_out, raw_err)
            print(json.dumps({
                'status': 'TIMEOUT',
                'model': MODELS[args.model],
                'session': session_meta,
                'usage': {},
                'evidence': evidence,
                'verified_tool_success': False,
                'tool_verification_status': 'unverified',
                'error': 'delegation exceeded timeout',
            }))
            return 1

        evidence = _store_execution_evidence(evidence_dir, stdout, stderr)

        try:
            output = json.loads(stdout)
        except json.JSONDecodeError:
            output = None

        if not isinstance(output, dict):
            if _detect_quota_exhaustion(None, stdout or '', stderr or ''):
                print(json.dumps({
                    'status': 'QUOTA_EXHAUSTED',
                    'exit_code': proc.returncode,
                    'model': MODELS[args.model],
                    'session': session_meta,
                    'usage': {},
                    'evidence': evidence,
                    'verified_tool_success': False,
                    'tool_verification_status': 'unverified',
                    'error': 'quota or capacity exhausted; stopping without fallback',
                }))
                return 1
            print(json.dumps({
                'status': 'ERROR',
                'exit_code': proc.returncode,
                'model': MODELS[args.model],
                'session': session_meta,
                'usage': {},
                'evidence': evidence,
                'verified_tool_success': False,
                'tool_verification_status': 'unverified',
                'error': 'invalid or missing JSON output; inspect private evidence logs',
            }))
            return 1

        conv_id = _bound_str(output.get('conversation_id') or output.get('session_id') or args.conversation, 128)
        session_info = {
            'conversation_id': conv_id,
            'resumed': bool(args.conversation),
        }
        usage = _sanitize_usage(output.get('usage'))

        if _detect_quota_exhaustion(output, stdout or '', stderr or ''):
            print(json.dumps({
                'status': 'QUOTA_EXHAUSTED',
                'exit_code': proc.returncode,
                'model': MODELS[args.model],
                'session': session_info,
                'usage': usage,
                'evidence': evidence,
                'verified_tool_success': False,
                'tool_verification_status': 'unverified',
                'error': 'quota or capacity exhausted; stopping without fallback',
            }, ensure_ascii=False))
            return 1

        diagnostic = (stderr or '').lower()
        denied = any(word in diagnostic for word in ('soft-denied', 'permission denied', 'requires approval', 'permission request'))
        response = str(output.get('response', ''))
        status = _bound_str(output.get('status', 'INVALID'), 32) or 'INVALID'
        result: dict[str, object] = {
            'status': status,
            'exit_code': proc.returncode,
            'model': MODELS[args.model],
            'session': session_info,
            'usage': usage,
            'evidence': evidence,
            'permission_notice': denied,
        }
        if output.get('error'):
            result['error'] = _bound_str(output['error'], 300)
        response_lower = response.lower()
        incomplete = (not response.strip() or 'command failed to run:' in response_lower or
                      ('compilation' in response_lower and 'could not be performed' in response_lower) or
                      ('tests' in response_lower and 'unverified' in response_lower))
        if incomplete:
            result['status'] = 'INCOMPLETE'
            result.setdefault('error', 'empty response or a reported command launch failure; inspect private evidence logs')

        run_ok = proc.returncode == 0 and result['status'] == 'SUCCESS' and not denied
        verified_tool_success, tool_verification_status = _evaluate_tool_verification(output, run_ok)
        result['verified_tool_success'] = verified_tool_success
        result['tool_verification_status'] = tool_verification_status

        print(json.dumps(result, ensure_ascii=False))
        return 0 if run_ok else 1
    finally:
        if 'gpu_fd' in locals():
            try:
                os.close(gpu_fd)
            except OSError:
                pass
        os.close(fd)


if __name__ == '__main__':
    sys.exit(main())
