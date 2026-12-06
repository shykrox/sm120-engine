"""Attest one CapyFlash greedy TFDUMP from IDs recorded independently by the server."""

import hashlib
import json
import re

if __package__:
    from .f010_compare_logits import npy
else:
    from f010_compare_logits import npy


VOCAB_SIZE = 248320
MAX_CONTEXT = 512
PROBE_PROMPT = "Bonjour."


def read_forced_ids(raw):
    words = raw.split()
    if not words or any(re.fullmatch(rb"[0-9]{1,6}", word) is None for word in words):
        raise ValueError("expected whitespace-separated decimal token IDs")
    ids = list(map(int, words))
    if any(token >= VOCAB_SIZE for token in ids):
        raise ValueError("forced token ID outside the Feyd89 vocabulary")
    return ids


def validate_history_length(ids, prompt_tokens):
    if not 1 <= prompt_tokens <= len(ids) - 2 or len(ids) > MAX_CONTEXT:
        raise ValueError("expected a prompt, at least two generated IDs, and at most 512 IDs in total")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def logit_paths(dump, positions):
    directory = dump / "logits"
    paths = {pos: directory / f"p{pos:06d}.npy" for pos in positions}
    if set(directory.glob("*.npy")) != set(paths.values()):
        raise ValueError("unexpected decode logit positions")
    return paths


def preserve_warmup_logits(dump):
    # A fresh CapyFlash server can emit logits during its own startup warmup.
    # Keep them out of the request witness without destroying that evidence.
    directory = dump / "logits"
    if not directory.exists():
        return
    paths = sorted(directory.glob("*.npy"))
    if paths:
        warmup = dump / "warmup-logits"
        warmup.mkdir(exist_ok=False)
        for path in paths:
            path.rename(warmup / path.name)


def require_int(fields, key, expected=None):
    value = fields.get(key)
    if type(value) is not int or value < 0 or (expected is not None and value != expected):
        raise ValueError(f"invalid {key}: {value!r} (expected {expected})")
    return value


def check_completion(response, count):
    request_id = response["id"]
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("missing HTTP request ID")
    choices = response["choices"]
    if len(choices) != 1 or choices[0]["finish_reason"] != "length":
        raise ValueError("expected one completion ending at the output limit")
    usage = response["usage"]
    prompt_tokens = require_int(usage, "prompt_tokens")
    cached_tokens = require_int(usage["prompt_tokens_details"], "cached_tokens")
    if not 0 <= cached_tokens <= prompt_tokens or prompt_tokens == 0:
        raise ValueError("invalid prompt or cache count")
    require_int(usage, "completion_tokens", count)
    require_int(usage, "total_tokens", prompt_tokens + count)
    return request_id, prompt_tokens, cached_tokens


def observed_ids(path):
    ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not ids or any(
        type(token) is not int or not 0 <= token < VOCAB_SIZE for token in ids
    ):
        raise ValueError(f"invalid token list in {path.name}")
    return ids


def attest(forced_ids, prompt, prompt_tokens, dump, complete):
    raw_ids = forced_ids.read_bytes()
    expected = read_forced_ids(raw_ids)
    validate_history_length(expected, prompt_tokens)
    if prompt == PROBE_PROMPT:
        raise ValueError("the witness must use a different text from the diagnostic probe")

    preserve_warmup_logits(dump)

    count = len(expected) - prompt_tokens
    witness_id, actual_prompt_count, cached = check_completion(complete(prompt, count), count)
    if cached:
        raise ValueError("expected a cold witness prompt")
    if actual_prompt_count != prompt_tokens:
        raise ValueError(f"witness prompt has {actual_prompt_count} IDs, expected {prompt_tokens}")

    # The first generated ID follows prefill. The final published ID is never consumed.
    positions = range(prompt_tokens, len(expected) - 1)
    witness_logits = {}
    for pos, path in logit_paths(dump, positions).items():
        values, header = npy(path)
        if header["shape"] != (VOCAB_SIZE,) or len(values) != VOCAB_SIZE:
            raise ValueError(f"unexpected logit shape at position {pos}")
        witness_logits[pos] = digest(path)

    probe_id, probe_count, probe_reused = check_completion(complete(PROBE_PROMPT, 1), 1)
    if probe_id == witness_id:
        raise ValueError("witness and diagnostic probe must be different requests")
    final_logits = {pos: digest(path) for pos, path in logit_paths(dump, positions).items()}
    if final_logits != witness_logits:
        raise ValueError("the diagnostic probe changed witness logits")

    reports = sorted((dump / "prefill-miss").glob("*/summary.json"))
    if len(reports) != 1:
        raise ValueError("expected exactly one server prefill-miss report")
    report = reports[0]
    history_path = report.with_name("old_context.tokens.json")
    probe_path = report.with_name("new_prompt.tokens.json")
    history = observed_ids(history_path)
    probe = observed_ids(probe_path)
    summary = json.loads(report.read_text(encoding="utf-8"))
    if summary.get("old_request") != "finished" or summary.get("new_request") != "finished":
        raise ValueError("server diagnostic requests must have finished")
    require_int(summary, "old_prompt_tokens", prompt_tokens)
    require_int(summary, "old_context_tokens", len(history))
    require_int(summary, "new_prompt_tokens", probe_count)
    require_int(summary, "reused_tokens", probe_reused)
    require_int(summary, "recomputed_tokens", probe_count - probe_reused)
    if len(probe) != probe_count or probe_count <= probe_reused:
        raise ValueError("expected a diagnostic probe with recomputed prompt IDs")
    common = next((i for i, pair in enumerate(zip(history, probe)) if pair[0] != pair[1]),
                  min(len(history), len(probe)))
    require_int(summary, "common_prefix_tokens", common)
    if len(history) != len(expected):
        raise ValueError(f"server recorded {len(history)} IDs, expected {len(expected)}")
    for index, (actual, planned) in enumerate(zip(history, expected)):
        if actual != planned:
            raise ValueError(f"history mismatch at index {index}: recorded {actual}, expected {planned}")

    return {
        "format": "f011-capy-forced-history/1",
        "witness_request_id": witness_id,
        "probe_request_id": probe_id,
        "witness_cached_prompt_tokens": cached,
        "forced_ids_sha256": hashlib.sha256(raw_ids).hexdigest(),
        "prompt_ids": history[:prompt_tokens],
        "generated_ids": history[prompt_tokens:],
        "prefill_miss": {
            "directory": str(report.parent.relative_to(dump)),
            "history_sha256": digest(history_path),
            "probe_prompt_sha256": digest(probe_path),
            "summary_sha256": digest(report),
        },
        "logits": {
            str(pos): {"consumed_id": history[pos], "forced_next_id": history[pos + 1], "sha256": sha}
            for pos, sha in witness_logits.items()
        },
    }
