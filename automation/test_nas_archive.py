#!/usr/bin/env python3
"""Unit tests for automation/nas_archive.py using local tempdirs and mock mounts."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nas_archive as na


def _write_mounts(path: Path, mount_point: Path, fs_type: str = "cifs") -> Path:
    mounts = path / "mounts"
    mounts.write_text(
        f"//nas.local/ai-assets {mount_point} {fs_type} rw,relatime 0 0\n",
        encoding="utf-8",
    )
    return mounts


class NasArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.src_a = self.base / "src_a"
        self.src_b = self.base / "src_b"
        self.nas_mount = self.base / "mnt_nas"
        self.nas_mount.mkdir()
        self.mounts_file = _write_mounts(self.base, self.nas_mount, "cifs")
        self.empty_proc = self.base / "proc"
        self.empty_proc.mkdir()

        (self.src_a / "sub").mkdir(parents=True)
        (self.src_a / "alpha.bin").write_bytes(b"hello-alpha")
        (self.src_a / "sub" / "beta.bin").write_bytes(b"hello-beta")
        (self.src_b).mkdir()
        (self.src_b / "gamma.txt").write_text("gamma-data\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_archive_verify_and_restore_preserves_originals(self) -> None:
        dest = self.nas_mount / "backup-01"
        result = na.archive_sources(
            [self.src_a, self.src_b],
            dest,
            mount=self.nas_mount,
            mounts_file=self.mounts_file,
            proc_root=self.empty_proc,
        )
        self.assertEqual(result["status"], "archived_and_verified")
        self.assertFalse(result["originals_deleted"])
        self.assertEqual(result["file_count"], 3)
        self.assertTrue((dest / "src_a" / "alpha.bin").is_file())
        self.assertTrue((dest / "src_a" / "sub" / "beta.bin").is_file())
        self.assertTrue((dest / "src_b" / "gamma.txt").is_file())
        self.assertTrue((dest / na.MANIFEST_FILENAME).is_file())
        # Originals must remain intact.
        self.assertEqual((self.src_a / "alpha.bin").read_bytes(), b"hello-alpha")
        self.assertEqual((self.src_b / "gamma.txt").read_text(encoding="utf-8"), "gamma-data\n")
        self.assertTrue(any("Originals were NOT deleted." in line for line in result["deletion_instructions"]))

        # Verify archive independently.
        ver = na.verify_archive(dest, mount=self.nas_mount, mounts_file=self.mounts_file)
        self.assertEqual(ver["files_verified"], 3)

        # Restore to test copy and verify.
        restored = self.base / "restored-test"
        res = na.restore_archive(dest, restored, mount=self.nas_mount, mounts_file=self.mounts_file)
        self.assertEqual(res["status"], "restored_and_verified")
        self.assertEqual(res["files_verified"], 3)
        self.assertEqual((restored / "src_a" / "sub" / "beta.bin").read_bytes(), b"hello-beta")

    def test_dry_run_writes_nothing(self) -> None:
        dest = self.nas_mount / "dry-01"
        result = na.archive_sources(
            [self.src_a],
            dest,
            mount=self.nas_mount,
            mounts_file=self.mounts_file,
            proc_root=self.empty_proc,
            dry_run=True,
        )
        self.assertEqual(result["status"], "dry_run")
        self.assertFalse(dest.exists())

    def test_fail_closed_non_cifs_mount(self) -> None:
        bad_mounts = _write_mounts(self.base, self.nas_mount, "ext4")
        with self.assertRaisesRegex(na.ArchiveError, "must be cifs"):
            na.archive_sources(
                [self.src_a],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=bad_mounts,
                proc_root=self.empty_proc,
            )

    def test_fail_closed_unavailable_nas_mount(self) -> None:
        empty_mounts = self.base / "empty_mounts"
        empty_mounts.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(na.ArchiveError, "NAS mount not present"):
            na.archive_sources(
                [self.src_a],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=empty_mounts,
                proc_root=self.empty_proc,
            )

    def test_fail_closed_existing_destination(self) -> None:
        dest = self.nas_mount / "exists"
        dest.mkdir()
        with self.assertRaisesRegex(na.ArchiveError, "already exists"):
            na.archive_sources(
                [self.src_a],
                dest,
                mount=self.nas_mount,
                mounts_file=self.mounts_file,
                proc_root=self.empty_proc,
            )

    def test_fail_closed_symlinks(self) -> None:
        (self.src_a / "link.bin").symlink_to(self.src_a / "alpha.bin")
        with self.assertRaisesRegex(na.ArchiveError, "symlink"):
            na.archive_sources(
                [self.src_a],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=self.mounts_file,
                proc_root=self.empty_proc,
            )

    def test_fail_closed_ambiguous_sources(self) -> None:
        nested = self.src_a / "sub"
        with self.assertRaisesRegex(na.ArchiveError, "overlapping"):
            na.archive_sources(
                [self.src_a, nested],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=self.mounts_file,
                proc_root=self.empty_proc,
            )

        other_parent = self.base / "other"
        other_parent.mkdir()
        dup_name = other_parent / "src_a"
        dup_name.mkdir()
        with self.assertRaisesRegex(na.ArchiveError, "ambiguous source root basename"):
            na.archive_sources(
                [self.src_a, dup_name],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=self.mounts_file,
                proc_root=self.empty_proc,
            )

    def test_fail_closed_active_lock_file_and_open_fd(self) -> None:
        (self.src_a / "job.lock").write_text("1234", encoding="utf-8")
        with self.assertRaisesRegex(na.ArchiveError, "active/lock/temp"):
            na.archive_sources(
                [self.src_a],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=self.mounts_file,
                proc_root=self.empty_proc,
            )
        (self.src_a / "job.lock").unlink()

        fd_dir = self.empty_proc / "99999" / "fd"
        fd_dir.mkdir(parents=True)
        (fd_dir / "3").symlink_to(self.src_a / "alpha.bin")
        with self.assertRaisesRegex(na.ArchiveError, "active open file handles"):
            na.archive_sources(
                [self.src_a],
                self.nas_mount / "b1",
                mount=self.nas_mount,
                mounts_file=self.mounts_file,
                proc_root=self.empty_proc,
            )

    def test_fail_closed_tampered_archive_on_verify(self) -> None:
        dest = self.nas_mount / "backup-tamper"
        na.archive_sources(
            [self.src_a],
            dest,
            mount=self.nas_mount,
            mounts_file=self.mounts_file,
            proc_root=self.empty_proc,
        )
        (dest / "src_a" / "alpha.bin").write_bytes(b"corrupted!!")
        with self.assertRaisesRegex(na.ArchiveError, "checksum mismatch"):
            na.verify_archive(dest, mount=self.nas_mount, mounts_file=self.mounts_file)

    def test_fail_closed_insufficient_space(self) -> None:
        fake_vfs = os.statvfs_result((4096, 4096, 100, 0, 0, 0, 0, 0, 0, 255))
        with mock.patch("nas_archive.os.statvfs", return_value=fake_vfs):
            with self.assertRaisesRegex(na.ArchiveError, "insufficient space"):
                na.archive_sources(
                    [self.src_a],
                    self.nas_mount / "b1",
                    mount=self.nas_mount,
                    mounts_file=self.mounts_file,
                    proc_root=self.empty_proc,
                )


if __name__ == "__main__":
    unittest.main()
