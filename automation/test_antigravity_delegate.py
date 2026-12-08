#!/usr/bin/env python3
"""Focused unit tests for automation/antigravity_delegate.py using mocks."""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import antigravity_delegate as ad


class _FakeProc:
    def __init__(self, stdout: str, stderr: str = '', returncode: int = 0, pid: int = 424242, timeout_exc: bool = False):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self.pid = pid
        self._timeout_exc = timeout_exc
        self.communicate_calls = 0

    def communicate(self, timeout=None):
        self.communicate_calls += 1
        if self._timeout_exc and self.communicate_calls == 1:
            raise subprocess.TimeoutExpired(cmd=['agy'], timeout=timeout or 1, output=self._stdout, stderr=self._stderr)
        return self._stdout, self._stderr


class AntigravityDelegateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.workspace = self.base / 'workspace'
        self.workspace.mkdir(mode=0o755)
        self.evidence_dir = self.base / 'evidence'
        self.state_dir = self.base / 'state'
        self.gpu_guard = self.base / 'gpu_guard'
        self.gpu_guard.mkdir(mode=0o755)
        self.fake_agy = self.base / 'agy'
        self.fake_agy.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
        os.chmod(self.fake_agy, 0o700)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_main(self, argv: list[str], proc: _FakeProc | None = None, extra_env: dict[str, str] | None = None):
        captured_popen: dict[str, object] = {}

        def fake_popen(cmd, **kwargs):
            captured_popen['cmd'] = cmd
            captured_popen['kwargs'] = kwargs
            return proc

        env_patch = {'GEMINI_API_KEY': 'secret-key', 'GOOGLE_API_KEY': 'secret-google'}
        if extra_env:
            env_patch.update(extra_env)

        stdout_buf = io.StringIO()
        with (
            mock.patch.object(ad, 'AGY_BIN', self.fake_agy),
            mock.patch.object(ad, 'LOCK_STATE_DIR', self.state_dir),
            mock.patch.object(ad, 'GPU_GUARD_PATH', self.gpu_guard),
            mock.patch('shutil.which', return_value='/usr/bin/bwrap'),
            mock.patch('subprocess.run', return_value=subprocess.CompletedProcess(['bwrap'], 0)),
            mock.patch('subprocess.Popen', side_effect=fake_popen) as popen_mock,
            mock.patch.dict(os.environ, env_patch, clear=False),
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            rc = ad.main(argv)
        return rc, stdout_buf.getvalue(), captured_popen, popen_mock

    def test_evidence_dir_validation_rejects_unsafe_paths(self) -> None:
        # Relative path
        with self.assertRaises(SystemExit):
            self._run_main(['--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                            '--task', 'check', '--evidence-dir', 'rel/evidence'])

        # Inside Git repository
        git_repo = self.base / 'repo'
        (git_repo / '.git').mkdir(parents=True)
        in_git = git_repo / 'ev'
        with self.assertRaises(SystemExit):
            self._run_main(['--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                            '--task', 'check', '--evidence-dir', str(in_git)])

        # Symlink evidence dir
        real_ev = self.base / 'real_ev'
        real_ev.mkdir(mode=0o700)
        sym_ev = self.base / 'sym_ev'
        sym_ev.symlink_to(real_ev)
        with self.assertRaises(SystemExit):
            self._run_main(['--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                            '--task', 'check', '--evidence-dir', str(sym_ev)])

        # Wrong mode (0755 instead of 0700)
        bad_mode_ev = self.base / 'bad_mode_ev'
        bad_mode_ev.mkdir(mode=0o755)
        os.chmod(bad_mode_ev, 0o755)
        with self.assertRaises(SystemExit):
            self._run_main(['--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                            '--task', 'check', '--evidence-dir', str(bad_mode_ev)])

        # Wrong owner
        owned_ev = self.base / 'other_owner_ev'
        owned_ev.mkdir(mode=0o700)
        os.chmod(owned_ev, 0o700)
        fake_stat = os.stat_result((stat.S_IFDIR | 0o700, 0, 0, 1, os.getuid() + 1, 0, 0, 0, 0, 0))
        with mock.patch('os.lstat', return_value=fake_stat):
            with self.assertRaises(SystemExit):
                self._run_main(['--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                                '--task', 'check', '--evidence-dir', str(owned_ev)])

    def test_success_hides_raw_response_writes_0600_evidence_and_keeps_safety(self) -> None:
        raw_payload = json.dumps({
            'status': 'SUCCESS',
            'conversation_id': 'conv-123',
            'response': 'RAW_SECRET_TRANSCRIPT_DO_NOT_ECHO',
            'usage': {'input_tokens': 10, 'output_tokens': 5},
        })
        proc = _FakeProc(stdout=raw_payload, stderr='diag-line\n', returncode=0)
        argv = [
            '--workspace', str(self.workspace),
            '--model', 'hydrogen-medium',
            '--task', 'run unit test',
            '--evidence-dir', str(self.evidence_dir),
            '--conversation', 'conv-000',
            '--timeout', '120',
        ]
        rc, out_str, captured, _ = self._run_main(argv, proc=proc)
        self.assertEqual(rc, 0)
        self.assertNotIn('RAW_SECRET_TRANSCRIPT_DO_NOT_ECHO', out_str)

        parsed = json.loads(out_str)
        self.assertEqual(parsed['status'], 'SUCCESS')
        self.assertEqual(parsed['model'], 'gemini-4-hydrogen-medium')
        self.assertEqual(parsed['session'], {'conversation_id': 'conv-123', 'resumed': True})
        self.assertEqual(parsed['usage'], {'input_tokens': 10, 'output_tokens': 5})
        self.assertFalse(parsed['verified_tool_success'])
        self.assertEqual(parsed['tool_verification_status'], 'unverified')
        self.assertNotIn('response', parsed)

        ev_dir_mode = stat.S_IMODE(os.lstat(self.evidence_dir).st_mode)
        self.assertEqual(ev_dir_mode, 0o700)

        stdout_file = Path(parsed['evidence']['stdout_path'])
        stderr_file = Path(parsed['evidence']['stderr_path'])
        self.assertEqual(stdout_file.parent, self.evidence_dir.resolve())
        self.assertEqual(stat.S_IMODE(os.lstat(stdout_file).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.lstat(stderr_file).st_mode), 0o600)
        self.assertEqual(stdout_file.read_text(encoding='utf-8'), raw_payload)
        self.assertEqual(stderr_file.read_text(encoding='utf-8'), 'diag-line\n')

        # Safety constraints: env stripped, GPU disabled, sandbox + no overage, conversation + timeout retained
        cmd = captured['cmd']
        self.assertIn('--sandbox', cmd)
        self.assertIn('--conversation', cmd)
        self.assertIn('conv-000', cmd)
        self.assertIn('--print-timeout', cmd)
        self.assertIn('120s', cmd)
        settings_idx = cmd.index('--settings') + 1
        settings = json.loads(cmd[settings_idx])
        self.assertFalse(settings['useG1Credits'])
        self.assertFalse(settings['allowNonWorkspaceAccess'])
        self.assertTrue(settings['enableTerminalSandbox'])

        env = captured['kwargs']['env']
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(env['NVIDIA_VISIBLE_DEVICES'], 'void')
        for blocked in ad.BLOCKED_ENV:
            self.assertNotIn(blocked, env)

        # Second run creates distinct unique filenames
        proc2 = _FakeProc(stdout=raw_payload, stderr='diag-2\n', returncode=0)
        rc2, out_str2, _, _ = self._run_main(argv, proc=proc2)
        self.assertEqual(rc2, 0)
        parsed2 = json.loads(out_str2)
        self.assertNotEqual(parsed2['evidence']['stdout_path'], parsed['evidence']['stdout_path'])

    def test_verified_tool_success_requires_actual_evidence(self) -> None:
        ok_payload = json.dumps({
            'status': 'SUCCESS',
            'conversation_id': 'conv-ok',
            'response': 'done',
            'tool_results': [{'name': 'edit_file', 'status': 'success'}],
        })
        rc, out_str, _, _ = self._run_main([
            '--workspace', str(self.workspace), '--model', 'neon-low',
            '--task', 'edit', '--evidence-dir', str(self.evidence_dir),
        ], proc=_FakeProc(stdout=ok_payload, returncode=0))
        self.assertEqual(rc, 0)
        parsed = json.loads(out_str)
        self.assertTrue(parsed['verified_tool_success'])
        self.assertEqual(parsed['tool_verification_status'], 'verified')

        fail_payload = json.dumps({
            'status': 'SUCCESS',
            'conversation_id': 'conv-fail',
            'response': 'done',
            'tool_results': [{'name': 'run_command', 'status': 'failed', 'error': 'nonzero'}],
        })
        rc2, out_str2, _, _ = self._run_main([
            '--workspace', str(self.workspace), '--model', 'neon-low',
            '--task', 'edit', '--evidence-dir', str(self.evidence_dir),
        ], proc=_FakeProc(stdout=fail_payload, returncode=0))
        self.assertEqual(rc2, 0)
        parsed2 = json.loads(out_str2)
        self.assertFalse(parsed2['verified_tool_success'])
        self.assertEqual(parsed2['tool_verification_status'], 'failed')

    def test_quota_exhaustion_stops_without_fallback(self) -> None:
        quota_payload = json.dumps({
            'status': 'ERROR',
            'conversation_id': 'conv-q',
            'error': 'HTTP 429: Resource exhausted / quota exceeded',
        })
        proc = _FakeProc(stdout=quota_payload, stderr='rate limit reached', returncode=1)
        rc, out_str, _, popen_mock = self._run_main([
            '--workspace', str(self.workspace), '--model', 'hydrogen-medium',
            '--task', 'check', '--evidence-dir', str(self.evidence_dir),
        ], proc=proc)
        self.assertEqual(rc, 1)
        self.assertEqual(popen_mock.call_count, 1)
        parsed = json.loads(out_str)
        self.assertEqual(parsed['status'], 'QUOTA_EXHAUSTED')
        self.assertFalse(parsed['verified_tool_success'])
        self.assertEqual(parsed['tool_verification_status'], 'unverified')
        self.assertTrue(Path(parsed['evidence']['stdout_path']).is_file())

    def test_timeout_kills_process_group_and_stores_evidence(self) -> None:
        proc = _FakeProc(stdout='partial-out', stderr='partial-err', returncode=1, timeout_exc=True)
        with mock.patch('os.killpg') as killpg_mock:
            rc, out_str, _, _ = self._run_main([
                '--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                '--task', 'slow', '--evidence-dir', str(self.evidence_dir), '--timeout', '5',
            ], proc=proc)
        self.assertEqual(rc, 1)
        killpg_mock.assert_called()
        parsed = json.loads(out_str)
        self.assertEqual(parsed['status'], 'TIMEOUT')
        self.assertFalse(parsed['verified_tool_success'])
        self.assertTrue(Path(parsed['evidence']['stdout_path']).is_file())
        self.assertTrue(Path(parsed['evidence']['stderr_path']).is_file())

    def test_lock_contention_returns_blocked(self) -> None:
        self.state_dir.mkdir(mode=0o700, parents=True)
        lock_file = self.state_dir / 'delegation.lock'
        held_fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(held_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rc, out_str, _, popen_mock = self._run_main([
                '--workspace', str(self.workspace), '--model', 'hydrogen-medium',
                '--task', 'check', '--evidence-dir', str(self.evidence_dir),
            ], proc=_FakeProc(stdout='{}'))
        finally:
            os.close(held_fd)
        self.assertEqual(rc, 2)
        self.assertEqual(popen_mock.call_count, 0)
        parsed = json.loads(out_str)
        self.assertEqual(parsed['status'], 'BLOCKED')
        self.assertFalse(parsed['verified_tool_success'])


if __name__ == '__main__':
    unittest.main()
