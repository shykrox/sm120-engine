#!/usr/bin/env python3
"""Deterministic token usage reader for explicit Codex JSONL and Gemini usage JSON inputs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

_GEMINI_KNOWN_TOKEN_KEYS = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "cached_input_tokens",
        "reasoning_output_tokens",
        "thought_tokens",
        "total_tokens",
        "prompt_token_count",
        "candidates_token_count",
        "cached_content_token_count",
        "thoughts_token_count",
        "total_token_count",
    }
)


class AgentTokenUsageError(RuntimeError):
    """Raised when token usage reporting encounters invalid inputs or fail-closed conditions."""


def parse_timestamp(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime, or None if invalid."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_cli_timestamp(value: str) -> datetime:
    """Parse a CLI timestamp argument or raise AgentTokenUsageError."""
    dt = parse_timestamp(value)
    if dt is None:
        raise AgentTokenUsageError(f"invalid ISO-8601 timestamp: {value}")
    return dt


def _format_dt(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_input_file(path: Path) -> Path:
    if path.is_symlink():
        raise AgentTokenUsageError(f"input path cannot be a symlink: {path}")
    if not path.exists() or not path.is_file():
        raise AgentTokenUsageError(f"input file does not exist: {path}")
    return path


def _extract_numeric_tokens(raw_usage: object) -> tuple[dict[str, int] | None, list[str]]:
    """Extract only integer token counts from a usage mapping; never retain text fields."""
    if not isinstance(raw_usage, dict):
        return None, ["missing_token_usage"]

    tokens: dict[str, int] = {}
    issues: list[str] = []
    for key in sorted(raw_usage.keys()):
        val = raw_usage[key]
        if isinstance(val, bool) or not isinstance(val, int):
            issues.append("non_integer_token_field")
            continue
        tokens[str(key)] = val

    if not tokens:
        issues.append("missing_token_usage")
        return None, sorted(set(issues))
    return tokens, sorted(set(issues))


def _detect_reset_fields(prev_tokens: dict[str, int], curr_tokens: dict[str, int]) -> list[dict[str, object]]:
    resets: list[dict[str, object]] = []
    for key in sorted(prev_tokens.keys() & curr_tokens.keys()):
        if curr_tokens[key] < prev_tokens[key]:
            resets.append(
                {
                    "field": key,
                    "previous": prev_tokens[key],
                    "current": curr_tokens[key],
                }
            )
    return resets


def _extract_codex_token_count(obj: object) -> tuple[bool, object, object]:
    """Return (is_token_count_event, timestamp_raw, total_token_usage_raw)."""
    if not isinstance(obj, dict):
        return False, None, None

    top_type = obj.get("type")
    if top_type == "event_msg":
        payload = obj.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != "token_count":
            return False, None, None
        ts_raw = obj.get("timestamp") if obj.get("timestamp") is not None else payload.get("timestamp")
        info = payload.get("info")
        usage_raw = info.get("total_token_usage") if isinstance(info, dict) else None
        return True, ts_raw, usage_raw

    if top_type == "token_count":
        ts_raw = obj.get("timestamp")
        info = obj.get("info")
        usage_raw = info.get("total_token_usage") if isinstance(info, dict) else None
        return True, ts_raw, usage_raw

    return False, None, None


def read_codex_jsonl_usage(
    path: Path,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, object]:
    """Stream a Codex JSONL file and compute delta from baseline to last in-window cumulative snapshot."""
    _validate_input_file(path)

    lines_read = 0
    malformed_lines = 0
    token_count_events = 0
    null_info_events = 0
    out_of_window_events = 0
    missing_timestamp_events = 0
    out_of_order_count = 0
    duplicate_ts_conflicts = 0
    duplicate_events = 0
    snapshot_count = 0

    pre_start_baseline: dict[str, object] | None = None
    in_window_candidates: list[dict[str, object]] = []
    reset_events: list[dict[str, object]] = []
    issues: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            lines_read += 1
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                malformed_lines += 1
                issues.add("malformed_jsonl_lines")
                continue

            is_tc, ts_raw, usage_raw = _extract_codex_token_count(obj)
            if not is_tc:
                continue
            token_count_events += 1

            ts_dt = parse_timestamp(ts_raw)
            is_pre_start = False
            if ts_dt is None:
                missing_timestamp_events += 1
                issues.add("missing_timestamp")
                if start is not None or end is not None:
                    continue
            else:
                if end is not None and ts_dt > end:
                    out_of_window_events += 1
                    continue
                if start is not None and ts_dt < start:
                    out_of_window_events += 1
                    is_pre_start = True

            if usage_raw is None:
                null_info_events += 1
                continue

            tokens, token_issues = _extract_numeric_tokens(usage_raw)
            issues.update(token_issues)
            if tokens is None:
                continue

            snap: dict[str, object] = {
                "line": line_no,
                "timestamp": _format_dt(ts_dt),
                "dt": ts_dt,
                "tokens": tokens,
            }

            if is_pre_start:
                assert ts_dt is not None
                if pre_start_baseline is None:
                    pre_start_baseline = snap
                else:
                    base_dt = pre_start_baseline["dt"]
                    base_line = pre_start_baseline["line"]
                    assert isinstance(base_dt, datetime) and isinstance(base_line, int)
                    if (ts_dt, line_no) > (base_dt, base_line):
                        pre_start_baseline = snap
                continue

            in_window_candidates.append(snap)

    first_snapshot: dict[str, object] | None = None
    last_snapshot: dict[str, object] | None = None
    prev_snapshot: dict[str, object] | None = pre_start_baseline if start is not None else None

    for snap in in_window_candidates:
        ts_dt = snap["dt"]
        tokens = snap["tokens"]
        line_no = snap["line"]
        assert isinstance(tokens, dict)

        if prev_snapshot is not None:
            prev_dt = prev_snapshot["dt"]
            prev_tokens = prev_snapshot["tokens"]
            assert isinstance(prev_tokens, dict)
            if isinstance(ts_dt, datetime) and isinstance(prev_dt, datetime):
                if ts_dt < prev_dt:
                    out_of_order_count += 1
                    issues.add("out_of_order_timestamps")
                elif ts_dt == prev_dt and tokens != prev_tokens:
                    duplicate_ts_conflicts += 1
                    issues.add("ambiguous_duplicate_timestamps")

            if tokens == prev_tokens:
                duplicate_events += 1
                continue

            resets = _detect_reset_fields(prev_tokens, tokens)
            if resets:
                issues.add("reset_detected")
                reset_events.append(
                    {
                        "line": line_no,
                        "timestamp": snap["timestamp"],
                        "fields": resets,
                    }
                )

        snapshot_count += 1
        if first_snapshot is None:
            first_snapshot = snap
        last_snapshot = snap
        prev_snapshot = snap

    effective_baseline = pre_start_baseline if start is not None else first_snapshot

    delta: dict[str, int] | None = None
    status = "ok"
    if snapshot_count == 0 or last_snapshot is None:
        issues.add("missing_snapshots")
        status = "missing"
    elif start is not None and effective_baseline is None:
        issues.add("missing_baseline")
        status = "unavailable"
    elif reset_events:
        status = "reset"
    else:
        assert effective_baseline is not None
        base_tokens = effective_baseline["tokens"]
        last_tokens = last_snapshot["tokens"]
        assert isinstance(base_tokens, dict) and isinstance(last_tokens, dict)
        if base_tokens.keys() != last_tokens.keys():
            issues.add("field_mismatch")
        delta = {
            key: last_tokens[key] - base_tokens[key]
            for key in sorted(base_tokens.keys() & last_tokens.keys())
        }
        if start is None and snapshot_count == 1:
            issues.add("single_snapshot_ambiguous")
        if issues & {
            "single_snapshot_ambiguous",
            "out_of_order_timestamps",
            "ambiguous_duplicate_timestamps",
            "malformed_jsonl_lines",
            "missing_timestamp",
            "field_mismatch",
            "non_integer_token_field",
        }:
            status = "ambiguous"

    def _public_snapshot(snap: dict[str, object] | None) -> dict[str, object] | None:
        if snap is None:
            return None
        return {
            "line": snap["line"],
            "timestamp": snap["timestamp"],
            "total_token_usage": snap["tokens"],
        }

    return {
        "path": str(path),
        "status": status,
        "issues": sorted(issues),
        "lines_read": lines_read,
        "malformed_lines": malformed_lines,
        "token_count_events": token_count_events,
        "null_info_events": null_info_events,
        "out_of_window_events": out_of_window_events,
        "missing_timestamp_events": missing_timestamp_events,
        "out_of_order_count": out_of_order_count,
        "duplicate_timestamp_conflicts": duplicate_ts_conflicts,
        "duplicate_events": duplicate_events,
        "snapshot_count": snapshot_count,
        "baseline_snapshot": _public_snapshot(effective_baseline),
        "first_snapshot": _public_snapshot(first_snapshot),
        "last_snapshot": _public_snapshot(last_snapshot),
        "delta": delta,
        "resets": reset_events,
    }


def _iter_gemini_records(data: object) -> list[tuple[str | None, dict[str, object]]]:
    """Normalize supported Gemini usage JSON shapes into (fallback_conv_id, record) pairs."""
    if isinstance(data, list):
        return [(None, item) for item in data if isinstance(item, dict)]

    if isinstance(data, dict):
        for container_key in ("records", "sessions", "conversations"):
            container = data.get(container_key)
            if isinstance(container, list):
                return [(None, item) for item in container if isinstance(item, dict)]

        if any(k in data for k in ("conversation_id", "conversationId", "session_id", "id")):
            return [(None, data)]

        pairs: list[tuple[str | None, dict[str, object]]] = []
        for key in sorted(data.keys()):
            val = data[key]
            if isinstance(val, dict):
                pairs.append((str(key), val))
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        pairs.append((str(key), item))
        return pairs

    raise AgentTokenUsageError("unsupported Gemini usage JSON root structure")


def _extract_gemini_usage_dict(record: dict[str, object]) -> object:
    for key in ("total_token_usage", "usage", "token_usage", "tokens"):
        if key in record and isinstance(record[key], dict):
            return record[key]
    inline = {k: record[k] for k in _GEMINI_KNOWN_TOKEN_KEYS if k in record}
    return inline if inline else None


def read_gemini_usage_json(
    path: Path,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, object]:
    """Read an explicit Gemini usage JSON file and choose final cumulative record per conversation id."""
    _validate_input_file(path)

    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AgentTokenUsageError(f"invalid JSON in Gemini usage file {path}: {exc.msg}") from exc

    records = _iter_gemini_records(raw_data)
    missing_conversation_id = 0
    missing_timestamp_events = 0
    out_of_window_events = 0
    file_issues: set[str] = set()
    grouped: dict[str, list[dict[str, object]]] = {}

    for seq_idx, (fallback_cid, rec) in enumerate(records):
        cid_raw = (
            rec.get("conversation_id")
            or rec.get("conversationId")
            or rec.get("session_id")
            or rec.get("id")
            or fallback_cid
        )
        if not isinstance(cid_raw, str) or not cid_raw.strip():
            missing_conversation_id += 1
            file_issues.add("missing_conversation_id")
            continue
        cid = cid_raw.strip()

        ts_raw = (
            rec.get("timestamp")
            or rec.get("updated_at")
            or rec.get("created_at")
            or rec.get("time")
        )
        ts_dt = parse_timestamp(ts_raw)
        if ts_dt is None:
            missing_timestamp_events += 1
            file_issues.add("missing_timestamp")
            if start is not None or end is not None:
                continue
        else:
            if start is not None and ts_dt < start:
                out_of_window_events += 1
                continue
            if end is not None and ts_dt > end:
                out_of_window_events += 1
                continue

        tokens, token_issues = _extract_numeric_tokens(_extract_gemini_usage_dict(rec))
        grouped.setdefault(cid, []).append(
            {
                "seq": seq_idx,
                "dt": ts_dt,
                "timestamp": _format_dt(ts_dt),
                "tokens": tokens,
                "issues": token_issues,
            }
        )

    conversations: list[dict[str, object]] = []
    totals: dict[str, int] = {}

    for cid in sorted(grouped.keys()):
        entries = grouped[cid]
        conv_issues: set[str] = set()
        has_ts_flags = {e["dt"] is not None for e in entries}
        if len(has_ts_flags) > 1:
            conv_issues.add("ambiguous_timestamps")

        ordered = sorted(
            entries,
            key=lambda e: (
                1 if e["dt"] is not None else 0,
                e["dt"] if isinstance(e["dt"], datetime) else datetime.min.replace(tzinfo=timezone.utc),
                int(e["seq"]),
            ),
        )

        prev_valid: dict[str, object] | None = None
        reset_events: list[dict[str, object]] = []
        for entry in ordered:
            conv_issues.update(entry["issues"])  # type: ignore[arg-type]
            tokens = entry["tokens"]
            if not isinstance(tokens, dict):
                continue
            if prev_valid is not None:
                prev_dt = prev_valid["dt"]
                prev_tokens = prev_valid["tokens"]
                assert isinstance(prev_tokens, dict)
                if entry["dt"] is not None and entry["dt"] == prev_dt and tokens != prev_tokens:
                    conv_issues.add("ambiguous_duplicate_timestamps")
                resets = _detect_reset_fields(prev_tokens, tokens)
                if resets:
                    conv_issues.add("reset_detected")
                    reset_events.append(
                        {
                            "timestamp": entry["timestamp"],
                            "fields": resets,
                        }
                    )
            prev_valid = entry

        valid_entries = [e for e in ordered if isinstance(e["tokens"], dict)]
        final_entry = valid_entries[-1] if valid_entries else ordered[-1]
        final_tokens = final_entry["tokens"] if isinstance(final_entry["tokens"], dict) else None
        if final_tokens is None:
            conv_issues.add("missing_token_usage")
        else:
            for k, v in final_tokens.items():
                totals[k] = totals.get(k, 0) + v

        file_issues.update(conv_issues)
        conversations.append(
            {
                "conversation_id": cid,
                "record_count": len(entries),
                "final_timestamp": final_entry["timestamp"],
                "final_usage": final_tokens,
                "issues": sorted(conv_issues),
                "resets": reset_events,
            }
        )

    if not conversations:
        file_issues.add("missing_conversations")

    status = "ok"
    if not conversations or "missing_token_usage" in file_issues or "missing_conversations" in file_issues:
        status = "missing"
    elif "reset_detected" in file_issues:
        status = "reset"
    elif file_issues:
        status = "ambiguous"

    return {
        "path": str(path),
        "status": status,
        "issues": sorted(file_issues),
        "records_read": len(records),
        "missing_conversation_id": missing_conversation_id,
        "missing_timestamp_events": missing_timestamp_events,
        "out_of_window_events": out_of_window_events,
        "conversations": conversations,
        "final_totals": {k: totals[k] for k in sorted(totals.keys())},
    }


def generate_agent_token_usage_report(
    *,
    codex_paths: list[Path] | None = None,
    gemini_paths: list[Path] | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, object]:
    """Generate a deterministic token usage report from explicit Codex/Gemini inputs."""
    codex_list = codex_paths or []
    gemini_list = gemini_paths or []
    if not codex_list and not gemini_list:
        raise AgentTokenUsageError("at least one --codex-jsonl or --gemini-usage path is required")
    if start is not None and end is not None and start > end:
        raise AgentTokenUsageError("start timestamp must be <= end timestamp")

    def _dedup_sorted(paths: list[Path]) -> list[Path]:
        seen: set[Path] = set()
        unique: list[Path] = []
        for p in paths:
            norm = Path(os.path.normpath(str(p)))
            if norm in seen:
                raise AgentTokenUsageError(f"duplicate input path specified: {norm}")
            seen.add(norm)
            unique.append(norm)
        return sorted(unique, key=str)

    codex_reports = [
        read_codex_jsonl_usage(p, start=start, end=end) for p in _dedup_sorted(codex_list)
    ]
    gemini_reports = [
        read_gemini_usage_json(p, start=start, end=end) for p in _dedup_sorted(gemini_list)
    ]

    all_issues: set[str] = set()
    statuses: set[str] = set()
    for rep in codex_reports + gemini_reports:
        statuses.add(str(rep["status"]))
        all_issues.update(rep["issues"])  # type: ignore[arg-type]

    overall_status = "ok"
    for candidate in ("missing", "unavailable", "reset", "ambiguous"):
        if candidate in statuses:
            overall_status = candidate
            break

    return {
        "status": overall_status,
        "issues": sorted(all_issues),
        "window": {
            "start": _format_dt(start),
            "end": _format_dt(end),
        },
        "codex": codex_reports,
        "gemini": gemini_reports,
    }


def format_text_report(report: dict[str, object]) -> str:
    """Format token usage report as compact deterministic text without prompt/transcript data."""
    window = report["window"]  # type: ignore[index]
    lines = [
        f"Status: {report['status']} | Window: {window['start'] or '*'} .. {window['end'] or '*'}",
    ]
    issues = report["issues"]  # type: ignore[index]
    if issues:
        lines.append(f"Issues: {', '.join(issues)}")  # type: ignore[arg-type]

    for entry in report["codex"]:  # type: ignore[index]
        lines.append(
            f"Codex {entry['path']}: status={entry['status']} "
            f"snapshots={entry['snapshot_count']} delta={entry['delta']}"
        )
    for entry in report["gemini"]:  # type: ignore[index]
        lines.append(
            f"Gemini {entry['path']}: status={entry['status']} "
            f"conversations={len(entry['conversations'])} totals={entry['final_totals']}"
        )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--codex-jsonl",
        action="append",
        type=Path,
        default=None,
        help="Explicit path to a Codex session JSONL file (repeatable).",
    )
    parser.add_argument(
        "--gemini-usage",
        action="append",
        type=Path,
        default=None,
        help="Explicit path to a Gemini usage JSON file (repeatable).",
    )
    parser.add_argument("--start", type=str, default=None, help="Inclusive ISO-8601 start timestamp.")
    parser.add_argument("--end", type=str, default=None, help="Inclusive ISO-8601 end timestamp.")
    parser.add_argument("--json", action="store_true", help="Emit deterministic JSON output.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write report to a new file (fail-closed if it already exists).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        start_dt = parse_cli_timestamp(args.start) if args.start is not None else None
        end_dt = parse_cli_timestamp(args.end) if args.end is not None else None
        report = generate_agent_token_usage_report(
            codex_paths=args.codex_jsonl,
            gemini_paths=args.gemini_usage,
            start=start_dt,
            end=end_dt,
        )
        output = (
            json.dumps(report, indent=2, sort_keys=True) + "\n"
            if args.json
            else format_text_report(report)
        )
        if args.out is not None:
            if args.out.exists() or args.out.is_symlink():
                raise AgentTokenUsageError(f"output file already exists (fail-closed): {args.out}")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as handle:
                handle.write(output)
        else:
            sys.stdout.write(output)
    except (AgentTokenUsageError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
