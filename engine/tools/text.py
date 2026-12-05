#!/usr/bin/env python3
"""Local-only Qwen3 tokenizer and text wrapper for the SM120 reference runner."""

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[2]
REFERENCE_MANIFEST = ROOT / "design" / "mission-02" / "qwen3-reference.json"
TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")


def parse_ids(value: str) -> list[int]:
    """Parse the runtime's comma-separated token-id syntax."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("token IDs must be a non-empty comma-separated list")
    parts = value.split(",")
    if any(not re.fullmatch(r"\s*[0-9]+\s*", part) for part in parts):
        raise ValueError("token IDs must be non-negative decimal integers separated by commas")
    return [int(part.strip(), 10) for part in parts]


def _as_ids(value) -> list[int]:
    if hasattr(value, "keys") and "input_ids" in value:
        value = value["input_ids"]
    if hasattr(value, "ids"):
        value = value.ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise ValueError("tokenizer did not return a list of token IDs")
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError("expected one token sequence")
        value = list(value[0])
    if any(type(token_id) is not int or token_id < 0 for token_id in value):
        raise ValueError("tokenizer returned an invalid token ID")
    return value


def _validate_ids(ids) -> list[int]:
    if not isinstance(ids, (list, tuple)):
        raise ValueError("token IDs must be a list")
    result = list(ids)
    if any(type(token_id) is not int or token_id < 0 for token_id in result):
        raise ValueError("token IDs must be non-negative integers")
    return result


def encode_text(tokenizer, text: str, *, add_special_tokens: bool = False) -> list[int]:
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return _as_ids(encoded)


def _tokenizer_size(tokenizer) -> int | None:
    try:
        size = len(tokenizer)
    except (AttributeError, TypeError):
        get_vocab_size = getattr(tokenizer, "get_vocab_size", None)
        if not callable(get_vocab_size):
            return None
        try:
            size = get_vocab_size(with_added_tokens=True)
        except TypeError:
            size = get_vocab_size()
    return size if type(size) is int and size >= 0 else None


def decode_text(tokenizer, ids, *, skip_special_tokens: bool = False) -> str:
    ids = _validate_ids(ids)
    size = _tokenizer_size(tokenizer)
    if size is not None:
        unknown = next((token_id for token_id in ids if token_id >= size), None)
        if unknown is not None:
            raise ValueError(
                f"token ID {unknown} is outside tokenizer vocabulary (size {size})"
            )
    return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def chat_ids(tokenizer, messages, *, enable_thinking: bool | None = None) -> list[int]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)):
            raise ValueError("each message must contain string role and content fields")
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_template):
        raise RuntimeError("chat templates require Transformers AutoTokenizer")
    kwargs = {"tokenize": True, "add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return _as_ids(apply_template(messages, **kwargs))


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read local JSON file {path.name}: {exc}") from exc


def verify_local_model(model_dir: pathlib.Path) -> pathlib.Path:
    """Require the locally pinned Qwen3-8B metadata/tokenizer; never fetch files."""
    try:
        model_dir = pathlib.Path(model_dir).expanduser().resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"model directory does not exist: {model_dir}") from exc
    if not model_dir.is_dir():
        raise ValueError(f"model path is not a directory: {model_dir}")
    if not REFERENCE_MANIFEST.is_file():
        raise ValueError(f"pinned Qwen3 reference manifest is missing: {REFERENCE_MANIFEST}")
    reference = _read_json(REFERENCE_MANIFEST)
    files = reference.get("files")
    if not isinstance(files, dict):
        raise ValueError("pinned Qwen3 reference manifest has no file records")

    config = _read_json(model_dir / "config.json")
    if config.get("model_type") != "qwen3":
        raise ValueError("only a local Qwen3 model directory is supported")

    for name in TOKENIZER_FILES:
        path = model_dir / name
        record = files.get(name)
        if not path.is_file() or not isinstance(record, dict):
            raise ValueError(f"required local Qwen3 file is missing: {name}")
        expected_hash = record.get("artifact_identity")
        if isinstance(expected_hash, str) and expected_hash.startswith("sha256:"):
            expected_hash = expected_hash.removeprefix("sha256:")
        else:
            expected_hash = record.get("sha256")
        expected_size = record.get("artifact_bytes", record.get("bytes"))
        if path.stat().st_size != expected_size or _sha256(path) != expected_hash:
            raise ValueError(f"{name} does not match the pinned Qwen3 reference files")
        if name == "tokenizer.json":
            with path.open("rb") as handle:
                if handle.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError("tokenizer.json is only a Git LFS pointer, not tokenizer data")
    return model_dir


def load_tokenizer(model_dir: pathlib.Path):
    """Load only verified local files, preferring Transformers for chat templates."""
    model_dir = verify_local_model(model_dir)
    try:
        from transformers import AutoTokenizer
    except ImportError:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "install transformers or tokenizers in the project environment; "
                "this tool does not install dependencies"
            ) from exc
        return Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )


def run_runtime(model, ids, generate: int, runtime: str = "sm120-run") -> dict:
    ids = _validate_ids(ids)
    if not ids:
        raise ValueError("at least one prompt token ID is required")
    if type(generate) is not int or generate < 1:
        raise ValueError("generation length must be a positive integer")
    command = [
        str(runtime), str(model), "--ids", ",".join(map(str, ids)),
        "--generate", str(generate), "--json",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(
            f"runtime exited with status {result.returncode}"
            + (f": {detail}" if detail else "")
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("runtime did not return valid JSON") from exc
    if not isinstance(payload, dict) or "generated_ids" not in payload:
        raise ValueError("runtime JSON must contain generated_ids")
    generated = payload["generated_ids"]
    if not isinstance(generated, list):
        raise ValueError("runtime generated_ids must be an array")
    payload["generated_ids"] = _validate_ids(generated)
    return payload


def positive_int(value: str) -> int:
    try:
        result = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _add_thinking_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thinking", dest="enable_thinking", action="store_true")
    group.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.set_defaults(enable_thinking=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    encode = commands.add_parser("encode", help="encode plain text with local tokenizer files")
    encode.add_argument("model", type=pathlib.Path)
    encode.add_argument("text")
    encode.add_argument("--add-special-tokens", action="store_true")
    encode.add_argument("--json", action="store_true", help="print an input_ids JSON object")

    decode = commands.add_parser("decode", help="decode comma-separated token IDs")
    decode.add_argument("model", type=pathlib.Path)
    decode.add_argument("ids")
    decode.add_argument("--skip-special-tokens", action="store_true")

    chat = commands.add_parser("chat", help="apply the pinned Qwen3 chat template")
    chat.add_argument("model", type=pathlib.Path)
    chat.add_argument("--system")
    chat.add_argument("--message", action="append", required=True, help="user message; repeat for more turns")
    chat.add_argument("--json", action="store_true", help="print an input_ids JSON object")
    _add_thinking_options(chat)

    generate = commands.add_parser("generate", help="call sm120-run with local-tokenizer IDs")
    generate.add_argument("model", type=pathlib.Path)
    prompt = generate.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--ids", help="comma-separated prompt token IDs")
    prompt.add_argument("--text", help="plain text prompt")
    prompt.add_argument("--message", action="append", help="chat user message; repeat for more turns")
    generate.add_argument("--system")
    generate.add_argument("--add-special-tokens", action="store_true", help="add tokenizer defaults for --text")
    generate.add_argument("--generate", type=positive_int, required=True)
    generate.add_argument("--runtime", default=os.environ.get("SM120_RUN", "sm120-run"))
    generate.add_argument("--preserve-special-tokens", action="store_true")
    _add_thinking_options(generate)
    return parser


def _print_ids(ids, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"input_ids": ids}, separators=(",", ":")))
    else:
        print(",".join(map(str, ids)))


def _chat_messages(system: str | None, user_messages: list[str]) -> list[dict[str, str]]:
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.extend({"role": "user", "content": message} for message in user_messages)
    return messages


def _run(args) -> int:
    tokenizer = load_tokenizer(args.model)
    if args.command == "encode":
        ids = encode_text(tokenizer, args.text, add_special_tokens=args.add_special_tokens)
        _print_ids(ids, args.json)
        return 0
    if args.command == "decode":
        print(decode_text(tokenizer, parse_ids(args.ids), skip_special_tokens=args.skip_special_tokens))
        return 0
    if args.command == "chat":
        messages = _chat_messages(args.system, args.message)
        ids = chat_ids(tokenizer, messages, enable_thinking=args.enable_thinking)
        _print_ids(ids, args.json)
        return 0

    if args.ids is not None:
        prompt_ids = parse_ids(args.ids)
    elif args.text is not None:
        if args.system is not None:
            raise ValueError("--system can only be used with --message")
        prompt_ids = encode_text(tokenizer, args.text, add_special_tokens=args.add_special_tokens)
    else:
        prompt_ids = chat_ids(
            tokenizer,
            _chat_messages(args.system, args.message),
            enable_thinking=args.enable_thinking,
        )
    payload = run_runtime(args.model, prompt_ids, args.generate, args.runtime)
    payload["prompt_ids"] = prompt_ids
    try:
        payload["text"] = decode_text(
            tokenizer,
            payload["generated_ids"],
            skip_special_tokens=not args.preserve_special_tokens,
        )
    except (IndexError, OverflowError, TypeError, ValueError) as exc:
        # Preserve the runtime's IDs even if a padded model-vocabulary ID has no tokenizer entry.
        payload["text"] = None
        payload["decode_error"] = str(exc)
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"text: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
