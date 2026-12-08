# Automation Maintenance Utilities

Deterministic, fail-closed maintenance scripts under `automation/`.

## `nas_archive.py`

Stream-copies explicit source directories to a verified CIFS mount (default `/mnt/nas/ai-assets`), preserving relative paths and writing `MANIFEST.sha256` and `ARCHIVE_METADATA.json` without archive/compression.

- **Fail-closed checks**: non-CIFS or missing mount, inaccessible/insufficient-space NAS, existing destination, symlinks anywhere in source/destination, overlapping or ambiguous source roots, non-regular files, active/lock suffixes (`.lock`, `.lck`, `.pid`, `.tmp`, `.part`), open `/proc/*/fd` handles, and pre/post-copy stat drift.
- **No automatic deletion**: originals are never deleted; the script emits explicit manual-deletion instructions only after archive verification.

### Examples

```bash
# Dry-run validation
python3 automation/nas_archive.py archive --source /abs/path/src --dest /mnt/nas/ai-assets/run-01 --dry-run

# Archive and verify destination
python3 automation/nas_archive.py archive --source /abs/path/src --dest /mnt/nas/ai-assets/run-01

# Verify archive independently
python3 automation/nas_archive.py verify --archive /mnt/nas/ai-assets/run-01

# Restore a test copy and verify SHA256 manifest
python3 automation/nas_archive.py restore --archive /mnt/nas/ai-assets/run-01 --dest /tmp/restore-test-01
```

## `usage_report.py`

Reports deterministic local directory usage (bytes, file/dir/symlink counts, top entries/files) and filesystem capacity (`statvfs`) without following symlinks.

```bash
python3 automation/usage_report.py --root /srv/ai/research/sm120-engine --top 10
python3 automation/usage_report.py --root /srv/ai/research/sm120-engine --json --out /tmp/usage.json
```

## Tests

```bash
python3 -m unittest discover -s automation -p 'test_*.py' -v
```

## Agent token reporting

`agent_token_usage.py --codex-jsonl SESSION --start TIME --end TIME --json` streams the record and uses the last cumulative snapshot before the window as its baseline. Missing baselines and counter resets are reported. Do not publish private session records.

`antigravity_delegate.py --workspace PROJECT --model hydrogen-medium --evidence-dir PRIVATE_DIR --task TASK` stores raw responses outside Git and emits a compact result. Independently validate edits and tests; an unverified tool result is not a pass.
