#!/usr/bin/env python3
"""Deterministic local disk and directory usage reporting utility."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


class UsageReportError(RuntimeError):
    """Raised when usage reporting encounters invalid inputs or fail-closed conditions."""


def _human_bytes(num_bytes: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{num_bytes} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def scan_root_usage(root: Path, *, top_n: int = 10) -> dict[str, object]:
    """Scan a single directory root deterministically without following symlinks."""
    if not root.is_absolute():
        raise UsageReportError(f"root path must be absolute: {root}")
    if root.is_symlink():
        raise UsageReportError(f"root path cannot be a symlink: {root}")
    if not root.exists() or not root.is_dir():
        raise UsageReportError(f"root directory does not exist: {root}")

    vfs = os.statvfs(root)
    fs_total = vfs.f_blocks * vfs.f_frsize
    fs_free = vfs.f_bavail * vfs.f_frsize
    fs_used = max(0, fs_total - vfs.f_bfree * vfs.f_frsize)

    total_bytes = 0
    file_count = 0
    dir_count = 0
    symlink_count = 0
    other_count = 0
    child_bytes: dict[str, int] = {}
    largest_files: list[tuple[int, str]] = []

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        dir_count += 1

        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = cur_dir / dname
            if dpath.is_symlink():
                symlink_count += 1
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            fpath = cur_dir / fname
            if fpath.is_symlink():
                symlink_count += 1
                continue
            st = fpath.stat(follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode):
                other_count += 1
                continue
            size = st.st_size
            file_count += 1
            total_bytes += size
            rel = fpath.relative_to(root)
            top_bucket = rel.parts[0] if len(rel.parts) > 1 else "."
            child_bytes[top_bucket] = child_bytes.get(top_bucket, 0) + size
            largest_files.append((size, rel.as_posix()))

    largest_files.sort(key=lambda item: (-item[0], item[1]))
    top_entries = [
        {"name": name, "bytes": size, "human": _human_bytes(size)}
        for name, size in sorted(child_bytes.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    ]
    top_files = [
        {"path": rel, "bytes": size, "human": _human_bytes(size)}
        for size, rel in largest_files[:top_n]
    ]

    return {
        "root": str(root),
        "total_bytes": total_bytes,
        "total_human": _human_bytes(total_bytes),
        "file_count": file_count,
        "dir_count": dir_count,
        "symlink_count": symlink_count,
        "other_count": other_count,
        "filesystem": {
            "total_bytes": fs_total,
            "used_bytes": fs_used,
            "available_bytes": fs_free,
            "total_human": _human_bytes(fs_total),
            "used_human": _human_bytes(fs_used),
            "available_human": _human_bytes(fs_free),
        },
        "top_entries": top_entries,
        "top_files": top_files,
    }


def generate_usage_report(roots: list[Path], *, top_n: int = 10) -> dict[str, object]:
    """Generate a deterministic usage report for explicit directory roots."""
    if not roots:
        raise UsageReportError("at least one root is required")
    if top_n < 0:
        raise UsageReportError("--top must be >= 0")

    unique_roots: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        norm = Path(os.path.normpath(str(root)))
        if norm in seen:
            raise UsageReportError(f"duplicate root specified: {norm}")
        seen.add(norm)
        unique_roots.append(norm)

    reports = [scan_root_usage(r, top_n=top_n) for r in sorted(unique_roots, key=str)]
    return {
        "roots": reports,
        "total_bytes": sum(int(r["total_bytes"]) for r in reports),
        "total_files": sum(int(r["file_count"]) for r in reports),
    }


def format_text_report(report: dict[str, object]) -> str:
    """Format a usage report dict as deterministic human-readable text."""
    lines: list[str] = []
    for entry in report["roots"]:  # type: ignore[index]
        fs = entry["filesystem"]
        lines.append(f"Root: {entry['root']}")
        lines.append(
            f"  Usage: {entry['total_human']} ({entry['total_bytes']} B) | "
            f"Files: {entry['file_count']} | Dirs: {entry['dir_count']} | "
            f"Symlinks: {entry['symlink_count']}"
        )
        lines.append(
            f"  Filesystem: total={fs['total_human']} used={fs['used_human']} "
            f"avail={fs['available_human']}"
        )
        if entry["top_entries"]:
            lines.append("  Top entries:")
            for item in entry["top_entries"]:
                lines.append(f"    {item['name']}: {item['human']} ({item['bytes']} B)")
        if entry["top_files"]:
            lines.append("  Top files:")
            for item in entry["top_files"]:
                lines.append(f"    {item['path']}: {item['human']} ({item['bytes']} B)")
    lines.append(
        f"Total across {len(report['roots'])} root(s): "  # type: ignore[arg-type]
        f"{_human_bytes(int(report['total_bytes']))} ({report['total_bytes']} B), "
        f"{report['total_files']} file(s)"
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        type=Path,
        default=None,
        help=f"Explicit absolute root directory to report (default: {DEFAULT_ROOT}).",
    )
    parser.add_argument("--top", type=int, default=10, help="Number of top entries/files to show.")
    parser.add_argument("--json", action="store_true", help="Emit deterministic JSON output.")
    parser.add_argument("--out", type=Path, default=None, help="Write report to new file (fail-closed if exists).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    roots = args.root if args.root is not None else [DEFAULT_ROOT]
    try:
        report = generate_usage_report(roots, top_n=args.top)
        output = (
            json.dumps(report, indent=2, sort_keys=True) + "\n"
            if args.json
            else format_text_report(report)
        )
        if args.out is not None:
            if args.out.exists() or args.out.is_symlink():
                raise UsageReportError(f"output file already exists (fail-closed): {args.out}")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as handle:
                handle.write(output)
        else:
            sys.stdout.write(output)
    except (UsageReportError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
