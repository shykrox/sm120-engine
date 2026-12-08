# Agent Efficiency & NAS Maintenance Report (F024B2)

## Scope & Status

- **Scope incomplete**: no widespread archival or deletion was performed, and **no GPU tests** were run.
- Historical SSD originals are retained in place; **no disk space was freed**.
- All figures below are operational usage and verification records, not financial/monetary accounting.

## Session Token Usage (F024B2)

### Antigravity / Gemini Sessions

| Model / Tier | Session ID | Tokens | Notes |
| --- | --- | ---: | --- |
| Neon High | `c0afa9ea-3685-45ba-88af-e9c688fefb8d` | 368,564 | Final cumulative including resumed (implementation) |
| Neon High | `1ce7c62b-0ef4-4ee3-9c53-e9b1f44a6c78` | 152,198 | Timed-out profile analysis |
| Hydrogen Medium | `d9eb663e-2100-41ff-9582-fb8cb5436a80` | 73,336 | Validation plan |
| Hydrogen Medium | `417860b2-1079-4d7e-bde1-7a2e0aeae9f8` | 124,895 | Report and plan |
| Hydrogen Medium | `7346f0ef-6a7f-49bd-ba6c-9f0b677fba58` | 50,060 | Documentation correction |
| **Total** | — | **769,053** | Without double-counting resumed record |

### Codex Delta (F024B2)

- **Input**: 28,200,310 tokens
- **Cached**: 28,149,760 tokens
- **Output**: 22,126 tokens
- **Reasoning subset**: 3,166 tokens
- **Total**: 28,222,436 tokens (usage only, not money)

### Quota Snapshot

- **Before**: 94.99% weekly, 81.38% 5h
- **After**: 93.53% weekly, 77.14% 5h

## NAS CIFS & Archival Checks

- **Mount**: `/mnt/nas/ai-assets` (CIFS client permissions `0700`, 230 GB free).
- **Smoke archive**: 27 bytes verified and test-restored.
- **M13 archive**: 9 files, 5,289,344 bytes verified and test-restored.
- **Retention**: Historical SSD originals retained; no disk freed.
- **Private raw logs**: Session raw logs remain stored locally at `/var/lib/agy-codex-private`, not on the NAS, due to unverified server-side ACLs.

## Tests & Wrapper Verification

- **Unit tests**: 29 tests passed (`automation/` test suite).
- **Hydrogen wrapper check**: New wrapper run with real Hydrogen created a file; CLI tool verification marked it unverified and it was independently checked.

## Automation Script Commands

From [automation/README.md](../../automation/README.md):

```bash
# Dry-run validation
python3 automation/nas_archive.py archive --source /abs/path/src --dest /mnt/nas/ai-assets/run-01 --dry-run

# Archive and verify destination
python3 automation/nas_archive.py archive --source /abs/path/src --dest /mnt/nas/ai-assets/run-01

# Verify archive independently
python3 automation/nas_archive.py verify --archive /mnt/nas/ai-assets/run-01

# Restore a test copy and verify SHA256 manifest
python3 automation/nas_archive.py restore --archive /mnt/nas/ai-assets/run-01 --dest /tmp/restore-test-01

# Local directory usage and capacity report
python3 automation/usage_report.py --root /srv/ai/research/sm120-engine --top 10
python3 automation/usage_report.py --root /srv/ai/research/sm120-engine --json --out /tmp/usage.json

# Unit tests
python3 -m unittest discover -s automation -p 'test_*.py' -v
```

## Caveats

- **Scope incomplete**: only smoke and M13 verification/test-restore runs were executed; no widespread archival or deletion occurred.
- **NAS server ACLs unverified**: client mount is `0700`, but server-side ACLs have not been verified; private session logs remain local under `/var/lib/agy-codex-private`.
- **No disk space freed**: all historical SSD originals remain untouched.
- **Quota evidence**: the initial figures were recorded from the CLI output; the final raw JSON is kept privately.
- **Wrapper verification**: the real Hydrogen wrapper file creation was marked unverified by the CLI and required independent checking.
- **Usage vs. cost**: Codex and Gemini token counts represent raw token usage, not monetary cost.
- **No GPU tests**: no GPU workloads or benchmarks were executed in this maintenance pass.
