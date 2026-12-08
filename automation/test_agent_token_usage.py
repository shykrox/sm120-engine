#!/usr/bin/env python3
"""Unit tests for automation/agent_token_usage.py using synthetic temp-dir fixtures."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_token_usage as atu


def _codex_event(ts: str | None, total_usage: dict[str, object] | None) -> str:
    payload: dict[str, object] = {
        "type": "token_count",
        "info": None if total_usage is None else {"total_token_usage": total_usage},
    }
    record: dict[str, object] = {"type": "event_msg", "payload": payload}
    if ts is not None:
        record["timestamp"] = ts
    return json.dumps(record)


class AgentTokenUsageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_codex_delta_not_summed_and_no_transcript_leaked(self) -> None:
        jsonl = self.base / "codex_session.jsonl"
        secret_prompt = "SENSITIVE_RAW_PROMPT_DO_NOT_EMIT"
        lines = [
            json.dumps({"timestamp": "2026-12-08T10:00:00Z", "type": "session_meta", "payload": {"prompt": secret_prompt}}),
            _codex_event("2026-12-08T10:00:30Z", {"input_tokens": 40, "cached_input_tokens": 10, "output_tokens": 10, "total_tokens": 50}),
            _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 30, "total_tokens": 130}),
            _codex_event("2026-12-08T10:02:30Z", None),
            json.dumps({"timestamp": "2026-12-08T10:02:00Z", "type": "response_item", "payload": {"text": secret_prompt}}),
            _codex_event("2026-12-08T10:03:00Z", {"input_tokens": 250, "cached_input_tokens": 50, "output_tokens": 80, "total_tokens": 330}),
            _codex_event("2026-12-08T10:05:00Z", {"input_tokens": 400, "cached_input_tokens": 100, "output_tokens": 120, "total_tokens": 520}),
            _codex_event("2026-12-08T10:10:00Z", {"input_tokens": 900, "cached_input_tokens": 200, "output_tokens": 300, "total_tokens": 1200}),
        ]
        jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        report = atu.generate_agent_token_usage_report(
            codex_paths=[jsonl],
            start=atu.parse_cli_timestamp("2026-12-08T10:01:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T10:05:00Z"),
        )
        self.assertEqual(report["status"], "ok")
        entry = report["codex"][0]
        self.assertEqual(entry["snapshot_count"], 3)
        self.assertEqual(entry["null_info_events"], 1)
        self.assertEqual(entry["out_of_window_events"], 2)
        # Delta must be last (400/100/120/520) minus pre-start baseline (40/10/10/50), never summed.
        self.assertEqual(
            entry["delta"],
            {
                "cached_input_tokens": 90,
                "input_tokens": 360,
                "output_tokens": 110,
                "total_tokens": 470,
            },
        )
        serialized = json.dumps(report, sort_keys=True)
        self.assertNotIn(secret_prompt, serialized)
        self.assertNotIn(secret_prompt, atu.format_text_report(report))

    def test_codex_missing_snapshots_and_missing_timestamp(self) -> None:
        jsonl = self.base / "codex_missing.jsonl"
        lines = [
            _codex_event(None, {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
            _codex_event("2026-12-08T10:00:00Z", None),
        ]
        jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        entry = atu.read_codex_jsonl_usage(
            jsonl,
            start=atu.parse_cli_timestamp("2026-12-08T09:00:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T11:00:00Z"),
        )
        self.assertEqual(entry["status"], "missing")
        self.assertIsNone(entry["delta"])
        self.assertIn("missing_snapshots", entry["issues"])
        self.assertIn("missing_timestamp", entry["issues"])

    def test_codex_ambiguous_single_out_of_order_and_malformed(self) -> None:
        single_jsonl = self.base / "single.jsonl"
        single_jsonl.write_text(
            _codex_event("2026-12-08T10:00:00Z", {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}) + "\n",
            encoding="utf-8",
        )
        single_res = atu.read_codex_jsonl_usage(single_jsonl)
        self.assertEqual(single_res["status"], "ambiguous")
        self.assertIn("single_snapshot_ambiguous", single_res["issues"])
        self.assertEqual(single_res["delta"], {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})

        ambig_jsonl = self.base / "ambig.jsonl"
        ambig_jsonl.write_text(
            "\n".join(
                [
                    "{not valid json",
                    _codex_event("2026-12-08T10:05:00Z", {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 150, "output_tokens": 30, "total_tokens": 180}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 160, "output_tokens": 30, "total_tokens": 190}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ambig_res = atu.read_codex_jsonl_usage(ambig_jsonl)
        self.assertEqual(ambig_res["status"], "ambiguous")
        self.assertIn("malformed_jsonl_lines", ambig_res["issues"])
        self.assertIn("out_of_order_timestamps", ambig_res["issues"])
        self.assertIn("ambiguous_duplicate_timestamps", ambig_res["issues"])

    def test_codex_reset_detected(self) -> None:
        jsonl = self.base / "reset.jsonl"
        jsonl.write_text(
            "\n".join(
                [
                    _codex_event("2026-12-08T10:00:00Z", {"input_tokens": 500, "output_tokens": 100, "total_tokens": 600}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        res = atu.read_codex_jsonl_usage(jsonl)
        self.assertEqual(res["status"], "reset")
        self.assertIsNone(res["delta"])
        self.assertIn("reset_detected", res["issues"])
        self.assertEqual(len(res["resets"]), 1)

    def test_codex_window_uses_most_recent_pre_start_baseline_and_counts_first_in_window_event(self) -> None:
        jsonl = self.base / "window_baseline.jsonl"
        jsonl.write_text(
            "\n".join(
                [
                    _codex_event("2026-12-08T09:50:00Z", {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
                    _codex_event("2026-12-08T09:55:00Z", {"input_tokens": 150, "output_tokens": 30, "total_tokens": 180}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 250, "output_tokens": 50, "total_tokens": 300}),
                    _codex_event("2026-12-08T10:05:00Z", {"input_tokens": 400, "output_tokens": 80, "total_tokens": 480}),
                    _codex_event("2026-12-08T10:15:00Z", {"input_tokens": 900, "output_tokens": 200, "total_tokens": 1100}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Single in-window event: first in-window event (10:01) must be counted against 09:55 baseline.
        single_res = atu.read_codex_jsonl_usage(
            jsonl,
            start=atu.parse_cli_timestamp("2026-12-08T10:00:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T10:02:00Z"),
        )
        self.assertEqual(single_res["status"], "ok")
        self.assertEqual(single_res["snapshot_count"], 1)
        self.assertEqual(single_res["baseline_snapshot"]["timestamp"], "2026-12-08T09:55:00Z")
        self.assertEqual(single_res["delta"], {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})

        # Multi-event window: first in-window event (+100/+20/+120) + second (+150/+30/+180) = +250/+50/+300.
        multi_res = atu.read_codex_jsonl_usage(
            jsonl,
            start=atu.parse_cli_timestamp("2026-12-08T10:00:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T10:10:00Z"),
        )
        self.assertEqual(multi_res["status"], "ok")
        self.assertEqual(multi_res["snapshot_count"], 2)
        self.assertEqual(multi_res["delta"], {"input_tokens": 250, "output_tokens": 50, "total_tokens": 300})

    def test_codex_missing_baseline_marks_unavailable_never_undercounts(self) -> None:
        jsonl = self.base / "no_baseline.jsonl"
        jsonl.write_text(
            "\n".join(
                [
                    # Event AT start is in-window, not strictly before start.
                    _codex_event("2026-12-08T10:00:00Z", {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
                    _codex_event("2026-12-08T10:05:00Z", {"input_tokens": 400, "output_tokens": 80, "total_tokens": 480}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        report = atu.generate_agent_token_usage_report(
            codex_paths=[jsonl],
            start=atu.parse_cli_timestamp("2026-12-08T10:00:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T10:10:00Z"),
        )
        self.assertEqual(report["status"], "unavailable")
        entry = report["codex"][0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertIsNone(entry["delta"])
        self.assertIn("missing_baseline", entry["issues"])

    def test_codex_excludes_duplicate_cumulative_events_and_detects_resets(self) -> None:
        dup_jsonl = self.base / "duplicates.jsonl"
        dup_jsonl.write_text(
            "\n".join(
                [
                    _codex_event("2026-12-08T09:55:00Z", {"input_tokens": 150, "output_tokens": 30, "total_tokens": 180}),
                    # Duplicate of baseline
                    _codex_event("2026-12-08T10:00:30Z", {"input_tokens": 150, "output_tokens": 30, "total_tokens": 180}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 250, "output_tokens": 50, "total_tokens": 300}),
                    # Duplicate of previous in-window snapshot
                    _codex_event("2026-12-08T10:02:00Z", {"input_tokens": 250, "output_tokens": 50, "total_tokens": 300}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        dup_res = atu.read_codex_jsonl_usage(
            dup_jsonl,
            start=atu.parse_cli_timestamp("2026-12-08T10:00:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T10:05:00Z"),
        )
        self.assertEqual(dup_res["status"], "ok")
        self.assertEqual(dup_res["duplicate_events"], 2)
        self.assertEqual(dup_res["snapshot_count"], 1)
        self.assertEqual(dup_res["delta"], {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})

        # Without start, duplicate of single snapshot still leaves snapshot_count=1 -> ambiguous.
        dup_single_jsonl = self.base / "dup_single.jsonl"
        dup_single_jsonl.write_text(
            "\n".join(
                [
                    _codex_event("2026-12-08T10:00:00Z", {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        dup_single_res = atu.read_codex_jsonl_usage(dup_single_jsonl)
        self.assertEqual(dup_single_res["status"], "ambiguous")
        self.assertEqual(dup_single_res["duplicate_events"], 1)
        self.assertEqual(dup_single_res["snapshot_count"], 1)
        self.assertIn("single_snapshot_ambiguous", dup_single_res["issues"])

        # Reset between pre-start baseline and first in-window event must be detected.
        reset_jsonl = self.base / "baseline_reset.jsonl"
        reset_jsonl.write_text(
            "\n".join(
                [
                    _codex_event("2026-12-08T09:55:00Z", {"input_tokens": 500, "output_tokens": 100, "total_tokens": 600}),
                    _codex_event("2026-12-08T10:01:00Z", {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        reset_res = atu.read_codex_jsonl_usage(
            reset_jsonl,
            start=atu.parse_cli_timestamp("2026-12-08T10:00:00Z"),
            end=atu.parse_cli_timestamp("2026-12-08T10:05:00Z"),
        )
        self.assertEqual(reset_res["status"], "reset")
        self.assertIsNone(reset_res["delta"])
        self.assertIn("reset_detected", reset_res["issues"])
        self.assertEqual(len(reset_res["resets"]), 1)

    def test_gemini_usage_chooses_final_cumulative_per_conversation(self) -> None:
        gem_file = self.base / "gemini_usage.json"
        raw_prompt = "GEMINI_RAW_PROMPT_SECRET"
        payload = {
            "records": [
                {
                    "conversation_id": "conv-a",
                    "timestamp": "2026-12-08T10:00:00Z",
                    "usage": {"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
                    "prompt": raw_prompt,
                },
                {
                    "conversation_id": "conv-a",
                    "timestamp": "2026-12-08T10:05:00Z",
                    "usage": {"input_tokens": 300, "output_tokens": 75, "total_tokens": 375},
                    "transcript": raw_prompt,
                },
                {
                    "conversation_id": "conv-b",
                    "timestamp": "2026-12-08T10:02:00Z",
                    "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
                },
            ]
        }
        gem_file.write_text(json.dumps(payload), encoding="utf-8")

        report = atu.generate_agent_token_usage_report(gemini_paths=[gem_file])
        self.assertEqual(report["status"], "ok")
        gem_res = report["gemini"][0]
        self.assertEqual(len(gem_res["conversations"]), 2)
        self.assertEqual(gem_res["conversations"][0]["conversation_id"], "conv-a")
        self.assertEqual(gem_res["conversations"][0]["final_usage"], {"input_tokens": 300, "output_tokens": 75, "total_tokens": 375})
        self.assertEqual(gem_res["final_totals"], {"input_tokens": 350, "output_tokens": 85, "total_tokens": 435})
        self.assertNotIn(raw_prompt, json.dumps(report))

    def test_gemini_reset_and_missing_conversation_id(self) -> None:
        gem_file = self.base / "gemini_anomalies.json"
        payload = [
            {"timestamp": "2026-12-08T10:00:00Z", "usage": {"input_tokens": 10}},
            {"conversation_id": "conv-r", "timestamp": "2026-12-08T10:00:00Z", "usage": {"input_tokens": 200, "total_tokens": 200}},
            {"conversation_id": "conv-r", "timestamp": "2026-12-08T10:05:00Z", "usage": {"input_tokens": 50, "total_tokens": 50}},
        ]
        gem_file.write_text(json.dumps(payload), encoding="utf-8")

        res = atu.read_gemini_usage_json(gem_file)
        self.assertEqual(res["status"], "reset")
        self.assertIn("missing_conversation_id", res["issues"])
        self.assertIn("reset_detected", res["issues"])
        self.assertEqual(res["conversations"][0]["final_usage"], {"input_tokens": 50, "total_tokens": 50})
        self.assertEqual(len(res["conversations"][0]["resets"]), 1)

    def test_cli_json_and_fail_closed_checks(self) -> None:
        jsonl = self.base / "cli.jsonl"
        jsonl.write_text(
            "\n".join(
                [
                    _codex_event("2026-12-08T10:00:00Z", {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
                    _codex_event("2026-12-08T10:02:00Z", {"input_tokens": 30, "output_tokens": 15, "total_tokens": 45}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out_file = self.base / "out.json"
        rc = atu.main(["--codex-jsonl", str(jsonl), "--json", "--out", str(out_file)])
        self.assertEqual(rc, 0)
        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(parsed["codex"][0]["delta"], {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30})

        # Fail-closed if output file already exists
        self.assertEqual(atu.main(["--codex-jsonl", str(jsonl), "--json", "--out", str(out_file)]), 1)
        # Fail-closed on missing inputs or invalid window
        self.assertEqual(atu.main([]), 1)
        self.assertEqual(
            atu.main(
                [
                    "--codex-jsonl",
                    str(jsonl),
                    "--start",
                    "2026-12-08T11:00:00Z",
                    "--end",
                    "2026-12-08T10:00:00Z",
                ]
            ),
            1,
        )

        sym = self.base / "sym.jsonl"
        sym.symlink_to(jsonl)
        with self.assertRaises(atu.AgentTokenUsageError):
            atu.read_codex_jsonl_usage(sym)
        with self.assertRaises(atu.AgentTokenUsageError):
            atu.read_codex_jsonl_usage(self.base / "does_not_exist.jsonl")


if __name__ == "__main__":
    unittest.main()
