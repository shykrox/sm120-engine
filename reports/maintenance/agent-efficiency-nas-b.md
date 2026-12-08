# Maintenance B — NAS archival and orchestration

Base `eac9c31c022eb5bcfe802b73f04b653a58282c0f`. No GPU benchmarks or engine arithmetic changes. Shared GPU guard held during the final local checksum and deletion checks.

## Archive and restoration

Archive root: `/mnt/nas/ai-assets/Research/sm120-engine-archive`. These archives contain M13 artifacts associated with commit `99b5837`; the original paths begin `engine/build/m13/`. Original files were removed only after archive SHA-256 verification, a full test restore, a second NAS and restored-copy verification, source hash comparison, unchanged size/mtime and open-handle checks. No tracked files were removed.

| NAS archive, relative to root | Original relative paths | Files | Logical bytes | Manifest |
|---|---|---:|---:|---|
| `m13-99b5837-nsys/engine/build/m13` | `m12-greedy-nsys`, `m12-ple-nsys`, `m13-device-route-nsys`, `m13-route-graph-nsys`, `residual-node-nsys` | 15 | 77,521,631 | [SHA-256](archives/m13-nsys.sha256) |
| `m13-99b5837-hista/engine/build/m13/parity` | `parity/factorial-history-a` | 18 | 1,399,370,791 | [SHA-256](archives/m13-factorial-history-a.sha256) |
| `m13-99b5837-histb/engine/build/m13/parity` | `parity/factorial-history-b` | 17 | 256,444,210 | [SHA-256](archives/m13-factorial-history-b.sha256) |

Total 50 files, 1,733,336,632 logical bytes. The separately archived M13 `profile` from maintenance A remains both locally and on the NAS. `replay-ple-nsys` remains local because `reports/mission-13/critical-path.md` references it directly; sibling stdout/stderr, active builds, ambiguous artifacts and historical fixtures remain local. Historical references to the moved directories require restoration first.

Restore into a new private temporary directory using `python3 -B automation/nas_archive.py restore --archive /mnt/nas/ai-assets/Research/sm120-engine-archive/ARCHIVE --dest /var/tmp/UNIQUE-RESTORE`, substituting the archive path from the table. The tool verifies every restored SHA-256. After checking destination names do not already exist, copy the five restored Nsight directories to `engine/build/m13/`, or the relevant restored factorial directory to `engine/build/m13/parity/`. Never overwrite newer results.

The CIFS mount reports 0700/0600 on the client and a server DACL with four allowed principals. Their memberships and share-level restrictions have not been independently established; private agent logs remain local. The NAS had 246,408,056,832 bytes free before and 244,674,621,440 bytes after. `/srv/ai` available space increased from 12,686,655,488 to 14,419,746,816 bytes (1,733,091,328 bytes observed; unrelated filesystem activity may affect this delta).

## Usage and orchestration

Gemini Hydrogen Medium session `e1d683bd-3a50-4b47-acd9-05fa48d9a18d` analyzed archival candidates and orchestration; 50,458 tokens reported. Raw session evidence remains private in `/var/lib/agy-codex-private/maintenance-b`. Gemini remaining quota before: weekly 94.31%, five-hour 76.77%; after: weekly 93.31%, five-hour 76.77%. These are service quota snapshots, not billing.

The Codex record's cumulative-counter delta from the prior snapshot through 2026-12-08T22:31:41Z was input 5,136,007, cached input 5,126,784, output 6,127, of which reasoning 1,952. This is an interim measurement and excludes subsequent calls; it is not a monetary cost. Future work batches independent reads, waits on long tasks without frequent polling, passes only changed scope and paths, and resumes an existing Gemini session when useful. `automation/agent_token_usage.py` computes counter deltas without summing cumulative events.

Remaining limitation: this was a conservative subset of approximately 11 GiB under `engine/build`. No blanket deletion was attempted; full archival remains open pending fixture/dependency inventory and NAS access-control clarification. Server-side SACL could not be read with current privileges.
