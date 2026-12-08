#!/usr/bin/env python3
"""Deterministic, fail-closed NAS archive, restore, and verification utility."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_NAS_MOUNT = Path("/mnt/nas/ai-assets")
DEFAULT_MOUNTS_FILE = Path("/proc/mounts")
DEFAULT_PROC_ROOT = Path("/proc")
MANIFEST_FILENAME = "MANIFEST.sha256"
METADATA_FILENAME = "ARCHIVE_METADATA.json"
CHUNK_SIZE = 1024 * 1024
ACTIVE_SUFFIXES = (".lock", ".lck", ".pid", ".tmp", ".part")


class ArchiveError(RuntimeError):
    """Raised when any fail-closed safety or verification check fails."""


@dataclass(frozen=True)
class SourceEntry:
    root_name: str
    rel_path: Path
    abs_path: Path
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class MountEntry:
    device: str
    mount_point: Path
    fs_type: str


def _unescape_mount_field(value: str) -> str:
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def parse_mounts(mounts_file: Path = DEFAULT_MOUNTS_FILE) -> list[MountEntry]:
    """Parse Linux /proc/mounts-formatted file into MountEntry records."""
    try:
        raw = mounts_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ArchiveError(f"cannot read mounts file {mounts_file}: {exc}") from exc

    entries: list[MountEntry] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ArchiveError(f"malformed mount line in {mounts_file}: {line!r}")
        device = _unescape_mount_field(parts[0])
        mount_point = Path(_unescape_mount_field(parts[1]))
        fs_type = parts[2]
        entries.append(MountEntry(device=device, mount_point=mount_point, fs_type=fs_type))
    return entries


def ensure_no_symlinks_in_ancestors(path: Path) -> None:
    """Fail closed if any existing prefix of path is a symlink."""
    if not path.is_absolute():
        raise ArchiveError(f"path must be absolute: {path}")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ArchiveError(f"symlink disallowed in path: {current}")


def verify_cifs_mount(
    target_path: Path,
    expected_mount: Path = DEFAULT_NAS_MOUNT,
    mounts_file: Path = DEFAULT_MOUNTS_FILE,
    *,
    require_writable: bool = True,
) -> MountEntry:
    """Verify target_path resides on expected_mount and that mount is active CIFS."""
    ensure_no_symlinks_in_ancestors(expected_mount)
    ensure_no_symlinks_in_ancestors(target_path)

    norm_mount = Path(os.path.normpath(str(expected_mount)))
    norm_target = Path(os.path.normpath(str(target_path)))
    try:
        norm_target.relative_to(norm_mount)
    except ValueError as exc:
        raise ArchiveError(
            f"destination {norm_target} is not inside expected NAS mount {norm_mount}"
        ) from exc

    mounts = parse_mounts(mounts_file)
    matching_expected = [m for m in mounts if m.mount_point == norm_mount]
    if not matching_expected:
        raise ArchiveError(f"NAS mount not present: {norm_mount}")
    mount_entry = matching_expected[-1]
    if mount_entry.fs_type.lower() != "cifs":
        raise ArchiveError(
            f"NAS mount {norm_mount} must be cifs, found {mount_entry.fs_type}"
        )

    # Ensure target_path does not cross into a different submount.
    best_match: MountEntry | None = None
    best_len = -1
    for entry in mounts:
        try:
            norm_target.relative_to(entry.mount_point)
        except ValueError:
            continue
        length = len(entry.mount_point.parts)
        if length > best_len:
            best_len = length
            best_match = entry
    if best_match is None or best_match.mount_point != norm_mount:
        actual = best_match.mount_point if best_match else None
        raise ArchiveError(
            f"destination {norm_target} resolves to mount {actual}, expected {norm_mount}"
        )

    if not norm_mount.is_dir():
        raise ArchiveError(f"NAS mount directory unavailable: {norm_mount}")
    needed_mode = os.R_OK | os.X_OK | (os.W_OK if require_writable else 0)
    if not os.access(norm_mount, needed_mode):
        raise ArchiveError(f"NAS mount permissions insufficient: {norm_mount}")
    try:
        os.statvfs(norm_mount)
    except OSError as exc:
        raise ArchiveError(f"NAS mount statvfs failed for {norm_mount}: {exc}") from exc

    return mount_entry


def validate_source_roots(sources: Iterable[Path]) -> list[Path]:
    """Validate explicit, non-overlapping, symlink-free source directories."""
    raw_list = list(sources)
    if not raw_list:
        raise ArchiveError("at least one explicit --source root is required")

    validated: list[Path] = []
    seen_names: set[str] = set()
    for src in raw_list:
        ensure_no_symlinks_in_ancestors(src)
        norm = Path(os.path.normpath(str(src)))
        if norm.is_symlink():
            raise ArchiveError(f"source root cannot be a symlink: {norm}")
        if not norm.exists():
            raise ArchiveError(f"source root does not exist: {norm}")
        if not norm.is_dir():
            raise ArchiveError(f"source root must be a directory: {norm}")
        if not norm.name:
            raise ArchiveError(f"source root must have a directory name: {norm}")
        if norm.name in seen_names:
            raise ArchiveError(
                f"ambiguous source root basename {norm.name!r}: multiple roots share name"
            )
        seen_names.add(norm.name)
        validated.append(norm)

    for i, a in enumerate(validated):
        for j, b in enumerate(validated):
            if i == j:
                continue
            if a == b or a in b.parents:
                raise ArchiveError(f"overlapping source roots disallowed: {a} and {b}")

    return sorted(validated, key=lambda p: p.name)


def _find_open_handles(roots: list[Path], proc_root: Path = DEFAULT_PROC_ROOT) -> list[str]:
    """Best-effort check of /proc/*/fd for open handles pointing inside source roots."""
    if not proc_root.is_dir():
        return []
    hits: list[str] = []
    for pid_dir in proc_root.iterdir():
        if not pid_dir.name.isdigit():
            continue
        fd_dir = pid_dir / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = Path(os.readlink(fd))
            except OSError:
                continue
            for root in roots:
                if target == root or root in target.parents:
                    hits.append(f"pid={pid_dir.name} fd={fd.name} -> {target}")
    return sorted(hits)


def scan_source_trees(
    roots: list[Path],
    *,
    proc_root: Path = DEFAULT_PROC_ROOT,
) -> list[SourceEntry]:
    """Deterministically scan source roots, failing closed on symlinks/specials/active files."""
    open_handles = _find_open_handles(roots, proc_root=proc_root)
    if open_handles:
        raise ArchiveError(
            "active open file handles detected in source roots: " + "; ".join(open_handles[:5])
        )

    entries: list[SourceEntry] = []
    seen_rel: set[Path] = set()
    for root in roots:
        root_stat = root.stat(follow_symlinks=False)
        root_dev = root_stat.st_dev
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            dirnames.sort()
            filenames.sort()
            cur_dir = Path(dirpath)
            if cur_dir.is_symlink():
                raise ArchiveError(f"symlink directory disallowed: {cur_dir}")
            cur_stat = cur_dir.stat(follow_symlinks=False)
            if cur_stat.st_dev != root_dev:
                raise ArchiveError(f"mount boundary crossing disallowed: {cur_dir}")

            for dname in dirnames:
                dpath = cur_dir / dname
                if dpath.is_symlink():
                    raise ArchiveError(f"symlink directory disallowed: {dpath}")

            for fname in filenames:
                fpath = cur_dir / fname
                if fpath.is_symlink():
                    raise ArchiveError(f"symlink file disallowed: {fpath}")
                st = fpath.stat(follow_symlinks=False)
                if st.st_dev != root_dev:
                    raise ArchiveError(f"mount boundary crossing disallowed: {fpath}")
                if not stat.S_ISREG(st.st_mode):
                    raise ArchiveError(f"non-regular file disallowed: {fpath}")
                if fname.endswith(ACTIVE_SUFFIXES):
                    raise ArchiveError(f"active/lock/temp file disallowed: {fpath}")

                rel_inside = fpath.relative_to(root)
                rel_path = Path(root.name) / rel_inside
                if rel_path in seen_rel:
                    raise ArchiveError(f"duplicate relative path: {rel_path}")
                seen_rel.add(rel_path)
                entries.append(
                    SourceEntry(
                        root_name=root.name,
                        rel_path=rel_path,
                        abs_path=fpath,
                        size=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                    )
                )

    entries.sort(key=lambda e: e.rel_path.as_posix())
    return entries


def sha256_file(path: Path) -> tuple[str, int]:
    """Compute SHA256 hex digest and byte count via streaming read."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def stream_copy_and_hash(src: Path, dst: Path) -> tuple[str, int]:
    """Stream-copy src to new file dst without compression, returning (sha256, bytes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    with src.open("rb") as reader, dst.open("xb") as writer:
        while True:
            chunk = reader.read(CHUNK_SIZE)
            if not chunk:
                break
            writer.write(chunk)
            digest.update(chunk)
            total += len(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest(), total


def _ensure_dest_absent(dest: Path) -> Path:
    ensure_no_symlinks_in_ancestors(dest)
    norm = Path(os.path.normpath(str(dest)))
    if norm.exists() or norm.is_symlink():
        raise ArchiveError(f"destination already exists (fail-closed): {norm}")
    return norm


def _check_free_space(mount_path: Path, required_bytes: int) -> None:
    stats = os.statvfs(mount_path)
    available = stats.f_bavail * stats.f_frsize
    if available < required_bytes:
        raise ArchiveError(
            f"insufficient space on {mount_path}: need {required_bytes} bytes, available {available} bytes"
        )


def parse_manifest(manifest_path: Path) -> dict[Path, str]:
    """Parse MANIFEST.sha256 and validate relative paths."""
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ArchiveError(f"manifest missing or invalid: {manifest_path}")
    mapping: dict[Path, str] = {}
    for lineno, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line:
            continue
        if "  " not in raw_line:
            raise ArchiveError(f"malformed manifest line {lineno}: {raw_line!r}")
        digest, rel_str = raw_line.split("  ", 1)
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ArchiveError(f"invalid sha256 in manifest line {lineno}: {digest!r}")
        rel = Path(rel_str)
        if rel.is_absolute() or ".." in rel.parts or not rel_str:
            raise ArchiveError(f"unsafe relative path in manifest line {lineno}: {rel_str!r}")
        if rel in mapping:
            raise ArchiveError(f"duplicate path in manifest: {rel}")
        mapping[rel] = digest
    return mapping


def verify_directory_against_manifest(
    directory: Path,
    manifest_map: dict[Path, str],
    *,
    allow_metadata: bool = True,
) -> dict[str, int]:
    """Verify every file in directory matches manifest_map with no extra files or symlinks."""
    ensure_no_symlinks_in_ancestors(directory)
    if not directory.is_dir() or directory.is_symlink():
        raise ArchiveError(f"directory missing or symlink: {directory}")

    ignored = {MANIFEST_FILENAME}
    if allow_metadata:
        ignored.add(METADATA_FILENAME)

    observed: set[Path] = set()
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(directory, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        if cur_dir.is_symlink():
            raise ArchiveError(f"symlink directory disallowed: {cur_dir}")
        for dname in dirnames:
            if (cur_dir / dname).is_symlink():
                raise ArchiveError(f"symlink directory disallowed: {cur_dir / dname}")
        for fname in filenames:
            fpath = cur_dir / fname
            if fpath.is_symlink():
                raise ArchiveError(f"symlink file disallowed: {fpath}")
            rel = fpath.relative_to(directory)
            if rel.parent == Path(".") and rel.name in ignored:
                continue
            if rel not in manifest_map:
                raise ArchiveError(f"untracked file present in {directory}: {rel}")
            actual_hash, size = sha256_file(fpath)
            expected_hash = manifest_map[rel]
            if actual_hash != expected_hash:
                raise ArchiveError(
                    f"checksum mismatch for {rel}: expected {expected_hash}, got {actual_hash}"
                )
            observed.add(rel)
            total_bytes += size

    missing = sorted(set(manifest_map.keys()) - observed, key=lambda p: p.as_posix())
    if missing:
        raise ArchiveError(f"missing files in {directory}: {', '.join(str(m) for m in missing[:5])}")

    return {"files_verified": len(observed), "bytes_verified": total_bytes}


def manual_deletion_instructions(sources: list[Path], archive_dest: Path) -> list[str]:
    """Return explicit, non-executed instructions for separate later manual deletion."""
    src_list = " ".join(str(s) for s in sources)
    return [
        "Originals were NOT deleted.",
        "Before any separate manual deletion:",
        f"1. Verify archive independently: python3 automation/nas_archive.py verify --archive {archive_dest}",
        f"2. Run and verify a test restore copy: python3 automation/nas_archive.py restore --archive {archive_dest} --dest /tmp/restore-test-<id>",
        f"3. After independent confirmation, manually inspect and remove only verified originals: {src_list}",
    ]


def archive_sources(
    sources: list[Path],
    dest: Path,
    *,
    mount: Path = DEFAULT_NAS_MOUNT,
    mounts_file: Path = DEFAULT_MOUNTS_FILE,
    proc_root: Path = DEFAULT_PROC_ROOT,
    dry_run: bool = False,
) -> dict[str, object]:
    """Archive explicit source roots to a CIFS NAS destination with SHA256 verification."""
    validated_sources = validate_source_roots(sources)
    norm_dest = _ensure_dest_absent(dest)
    mount_entry = verify_cifs_mount(
        norm_dest, expected_mount=mount, mounts_file=mounts_file, require_writable=not dry_run
    )
    entries = scan_source_trees(validated_sources, proc_root=proc_root)
    total_bytes = sum(e.size for e in entries)
    _check_free_space(mount_entry.mount_point, total_bytes)

    if dry_run:
        return {
            "status": "dry_run",
            "sources": [str(s) for s in validated_sources],
            "dest": str(norm_dest),
            "mount": str(mount_entry.mount_point),
            "fs_type": mount_entry.fs_type,
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "originals_deleted": False,
        }

    norm_dest.mkdir(parents=True, exist_ok=False)
    manifest_lines: list[str] = []
    manifest_map: dict[Path, str] = {}

    for entry in entries:
        pre_stat = entry.abs_path.stat(follow_symlinks=False)
        if pre_stat.st_size != entry.size or pre_stat.st_mtime_ns != entry.mtime_ns:
            raise ArchiveError(f"source file modified before copy (active file): {entry.abs_path}")

        dst_file = norm_dest / entry.rel_path
        src_hash, copied_bytes = stream_copy_and_hash(entry.abs_path, dst_file)

        post_stat = entry.abs_path.stat(follow_symlinks=False)
        if post_stat.st_size != entry.size or post_stat.st_mtime_ns != entry.mtime_ns:
            raise ArchiveError(f"source file modified during copy (active file): {entry.abs_path}")
        if copied_bytes != entry.size:
            raise ArchiveError(
                f"copied byte count mismatch for {entry.rel_path}: {copied_bytes} != {entry.size}"
            )

        dst_hash, dst_bytes = sha256_file(dst_file)
        if dst_hash != src_hash or dst_bytes != copied_bytes:
            raise ArchiveError(f"destination verification failed for {dst_file}")

        manifest_lines.append(f"{src_hash}  {entry.rel_path.as_posix()}\n")
        manifest_map[entry.rel_path] = src_hash

    manifest_path = norm_dest / MANIFEST_FILENAME
    manifest_path.write_text("".join(manifest_lines), encoding="utf-8")

    metadata = {
        "sources": [str(s) for s in validated_sources],
        "dest": str(norm_dest),
        "mount": str(mount_entry.mount_point),
        "fs_type": mount_entry.fs_type,
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "originals_deleted": False,
    }
    (norm_dest / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    verify_stats = verify_directory_against_manifest(norm_dest, manifest_map, allow_metadata=True)
    return {
        **metadata,
        "status": "archived_and_verified",
        "verified": verify_stats,
        "deletion_instructions": manual_deletion_instructions(validated_sources, norm_dest),
    }


def verify_archive(
    archive_dir: Path,
    *,
    mount: Path | None = None,
    mounts_file: Path = DEFAULT_MOUNTS_FILE,
) -> dict[str, object]:
    """Verify an archive directory against its MANIFEST.sha256."""
    ensure_no_symlinks_in_ancestors(archive_dir)
    norm_archive = Path(os.path.normpath(str(archive_dir)))
    if mount is not None:
        verify_cifs_mount(
            norm_archive, expected_mount=mount, mounts_file=mounts_file, require_writable=False
        )
    manifest_map = parse_manifest(norm_archive / MANIFEST_FILENAME)
    stats = verify_directory_against_manifest(norm_archive, manifest_map, allow_metadata=True)
    return {
        "status": "verified",
        "archive": str(norm_archive),
        **stats,
    }


def restore_archive(
    archive_dir: Path,
    dest: Path,
    *,
    mount: Path | None = None,
    mounts_file: Path = DEFAULT_MOUNTS_FILE,
) -> dict[str, object]:
    """Stream-copy and verify a restored copy from archive_dir to a new dest directory."""
    ensure_no_symlinks_in_ancestors(archive_dir)
    norm_archive = Path(os.path.normpath(str(archive_dir)))
    if not norm_archive.is_dir() or norm_archive.is_symlink():
        raise ArchiveError(f"archive directory missing or symlink: {norm_archive}")
    if mount is not None:
        verify_cifs_mount(
            norm_archive, expected_mount=mount, mounts_file=mounts_file, require_writable=False
        )

    norm_dest = _ensure_dest_absent(dest)
    manifest_map = parse_manifest(norm_archive / MANIFEST_FILENAME)
    verify_directory_against_manifest(norm_archive, manifest_map, allow_metadata=True)

    norm_dest.mkdir(parents=True, exist_ok=False)
    for rel_path, expected_hash in sorted(manifest_map.items(), key=lambda item: item[0].as_posix()):
        src_file = norm_archive / rel_path
        dst_file = norm_dest / rel_path
        copied_hash, _ = stream_copy_and_hash(src_file, dst_file)
        if copied_hash != expected_hash:
            raise ArchiveError(f"restore copy hash mismatch for {rel_path}")

    (norm_dest / MANIFEST_FILENAME).write_text(
        (norm_archive / MANIFEST_FILENAME).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    verify_stats = verify_directory_against_manifest(norm_dest, manifest_map, allow_metadata=False)
    return {
        "status": "restored_and_verified",
        "archive": str(norm_archive),
        "dest": str(norm_dest),
        **verify_stats,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_arch = sub.add_parser("archive", help="Archive explicit source roots to CIFS NAS.")
    p_arch.add_argument("--source", action="append", required=True, type=Path, help="Explicit absolute source root.")
    p_arch.add_argument("--dest", required=True, type=Path, help="New destination directory under NAS mount.")
    p_arch.add_argument("--mount", default=DEFAULT_NAS_MOUNT, type=Path, help="Expected CIFS mountpoint.")
    p_arch.add_argument("--mounts-file", default=DEFAULT_MOUNTS_FILE, type=Path, help="Mounts file path.")
    p_arch.add_argument("--dry-run", action="store_true", help="Validate and report plan without copying.")
    p_arch.add_argument("--json", action="store_true", help="Emit deterministic JSON output.")

    p_ver = sub.add_parser("verify", help="Verify an archive directory against MANIFEST.sha256.")
    p_ver.add_argument("--archive", required=True, type=Path, help="Archive directory to verify.")
    p_ver.add_argument("--mount", default=None, type=Path, help="Optional expected CIFS mountpoint.")
    p_ver.add_argument("--mounts-file", default=DEFAULT_MOUNTS_FILE, type=Path, help="Mounts file path.")
    p_ver.add_argument("--json", action="store_true", help="Emit deterministic JSON output.")

    p_res = sub.add_parser("restore", help="Restore and verify a test/target copy from an archive.")
    p_res.add_argument("--archive", required=True, type=Path, help="Source archive directory.")
    p_res.add_argument("--dest", required=True, type=Path, help="New destination directory for restored copy.")
    p_res.add_argument("--mount", default=None, type=Path, help="Optional expected CIFS mountpoint for archive.")
    p_res.add_argument("--mounts-file", default=DEFAULT_MOUNTS_FILE, type=Path, help="Mounts file path.")
    p_res.add_argument("--json", action="store_true", help="Emit deterministic JSON output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "archive":
            result = archive_sources(
                args.source,
                args.dest,
                mount=args.mount,
                mounts_file=args.mounts_file,
                dry_run=args.dry_run,
            )
        elif args.command == "verify":
            result = verify_archive(
                args.archive,
                mount=args.mount,
                mounts_file=args.mounts_file,
            )
        elif args.command == "restore":
            result = restore_archive(
                args.archive,
                args.dest,
                mount=args.mount,
                mounts_file=args.mounts_file,
            )
        else:
            raise ArchiveError(f"unsupported command: {args.command}")
    except (ArchiveError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for key in sorted(result.keys()):
            val = result[key]
            if isinstance(val, list):
                print(f"{key}:")
                for item in val:
                    print(f"  {item}")
            else:
                print(f"{key}: {val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
