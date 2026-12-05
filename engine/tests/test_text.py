"""Tests for the local Qwen3 text/tokenizer utility."""

import importlib.util
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXT_TOOL = ROOT / "engine" / "tools" / "text.py"
SPEC = importlib.util.spec_from_file_location("sm120_text", TEXT_TOOL)
TEXT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TEXT)


class Encoding:
    def __init__(self, ids):
        self.ids = ids


class RecordingTokenizer:
    def __init__(self):
        self.encode_call = None
        self.decode_call = None
        self.chat_call = None

    def encode(self, text, *, add_special_tokens):
        self.encode_call = (text, add_special_tokens)
        return Encoding([17, 23])

    def decode(self, ids, *, skip_special_tokens):
        self.decode_call = (ids, skip_special_tokens)
        return "decoded text"

    def apply_chat_template(self, messages, **kwargs):
        self.chat_call = (messages, kwargs)
        return {"input_ids": [[151644, 872, 151645]]}


class SizedTokenizer(RecordingTokenizer):
    def __len__(self):
        return 10


class TextToolCliTests(unittest.TestCase):
    def test_help_lists_text_operations_without_loading_model_libraries(self):
        result = subprocess.run(
            [sys.executable, str(TEXT_TOOL), "--help"],
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("encode", result.stdout)
        self.assertIn("decode", result.stdout)
        self.assertIn("chat", result.stdout)
        self.assertIn("generate", result.stdout)


class TextToolUnitTests(unittest.TestCase):
    def test_parse_ids_reads_comma_separated_nonnegative_integers(self):
        self.assertTrue(hasattr(TEXT, "parse_ids"), "parse_ids is not implemented")
        self.assertEqual(TEXT.parse_ids("1, 2,151645"), [1, 2, 151645])

    def test_parse_ids_rejects_empty_negative_and_non_integer_items(self):
        self.assertTrue(hasattr(TEXT, "parse_ids"), "parse_ids is not implemented")
        for value in ("", ",1", "1,", "1,,2", "-1", "1,word"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TEXT.parse_ids(value)

    def test_encode_text_uses_library_encoder_without_implicit_special_tokens(self):
        self.assertTrue(hasattr(TEXT, "encode_text"), "encode_text is not implemented")
        tokenizer = RecordingTokenizer()
        self.assertEqual(TEXT.encode_text(tokenizer, "Bonjour"), [17, 23])
        self.assertEqual(tokenizer.encode_call, ("Bonjour", False))

    def test_decode_text_preserves_special_tokens_unless_asked_to_skip(self):
        self.assertTrue(hasattr(TEXT, "decode_text"), "decode_text is not implemented")
        tokenizer = RecordingTokenizer()
        self.assertEqual(TEXT.decode_text(tokenizer, [17, 23]), "decoded text")
        self.assertEqual(tokenizer.decode_call, ([17, 23], False))
        self.assertEqual(
            TEXT.decode_text(tokenizer, [17, 23], skip_special_tokens=True),
            "decoded text",
        )
        self.assertEqual(tokenizer.decode_call, ([17, 23], True))

    def test_decode_text_rejects_ids_outside_tokenizer_vocabulary(self):
        self.assertTrue(hasattr(TEXT, "decode_text"), "decode_text is not implemented")
        with self.assertRaisesRegex(ValueError, "outside tokenizer vocabulary"):
            TEXT.decode_text(SizedTokenizer(), [10])

    def test_chat_ids_uses_library_template_and_generation_prompt(self):
        self.assertTrue(hasattr(TEXT, "chat_ids"), "chat_ids is not implemented")
        tokenizer = RecordingTokenizer()
        messages = [{"role": "user", "content": "Bonjour"}]
        self.assertEqual(
            TEXT.chat_ids(tokenizer, messages, enable_thinking=False),
            [151644, 872, 151645],
        )
        self.assertEqual(tokenizer.chat_call, (
            messages,
            {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False},
        ))

    def test_generate_invokes_sm120_run_cli_and_returns_generated_ids(self):
        self.assertTrue(hasattr(TEXT, "run_runtime"), "run_runtime is not implemented")
        with tempfile.TemporaryDirectory(prefix="m03-text-") as temp_dir:
            runtime = pathlib.Path(temp_dir) / "sm120-run"
            runtime.write_text(textwrap.dedent("""\
                #!/bin/sh
                [ "$#" -eq 6 ] || exit 17
                [ "$1" = "toy-model" ] || exit 17
                [ "$2" = "--ids" ] || exit 17
                [ "$3" = "11,12" ] || exit 17
                [ "$4" = "--generate" ] || exit 17
                [ "$5" = "4" ] || exit 17
                [ "$6" = "--json" ] || exit 17
                printf '%s\\n' '{"generated_ids":[9,10]}'
            """), encoding="utf-8")
            runtime.chmod(runtime.stat().st_mode | stat.S_IXUSR)

            result = TEXT.run_runtime("toy-model", [11, 12], 4, str(runtime))

        self.assertEqual(result["generated_ids"], [9, 10])

    def test_generate_rejects_runtime_json_without_generated_ids(self):
        self.assertTrue(hasattr(TEXT, "run_runtime"), "run_runtime is not implemented")
        with tempfile.TemporaryDirectory(prefix="m03-text-") as temp_dir:
            runtime = pathlib.Path(temp_dir) / "sm120-run"
            runtime.write_text("#!/bin/sh\nprintf '%s\\n' '{}'\n", encoding="utf-8")
            runtime.chmod(runtime.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(ValueError):
                TEXT.run_runtime("toy-model", [11], 1, str(runtime))


@unittest.skipUnless(os.environ.get("QWEN3_MODEL_DIR"), "set QWEN3_MODEL_DIR for official local-tokenizer tests")
class OfficialQwen3TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = TEXT.load_tokenizer(pathlib.Path(os.environ["QWEN3_MODEL_DIR"]))

    def test_official_local_tokenizer_round_trips_text(self):
        ids = TEXT.encode_text(self.tokenizer, "Bonjour")
        self.assertTrue(ids)
        self.assertEqual(TEXT.decode_text(self.tokenizer, ids), "Bonjour")

    def test_official_chat_template_builds_assistant_generation_prefix(self):
        ids = TEXT.chat_ids(self.tokenizer, [{"role": "user", "content": "Bonjour"}])
        rendered = TEXT.decode_text(self.tokenizer, ids)
        self.assertIn("<|im_start|>user\nBonjour<|im_end|>", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n"), rendered)

    def test_official_chat_template_can_disable_thinking(self):
        messages = [{"role": "user", "content": "Bonjour"}]
        enabled = TEXT.decode_text(self.tokenizer, TEXT.chat_ids(self.tokenizer, messages, enable_thinking=True))
        disabled = TEXT.decode_text(self.tokenizer, TEXT.chat_ids(self.tokenizer, messages, enable_thinking=False))
        self.assertNotIn("<think>\n\n</think>\n\n", enabled)
        self.assertIn("<think>\n\n</think>\n\n", disabled)

    def test_cli_passes_official_chat_ids_to_runtime_and_keeps_json_ids(self):
        model_dir = pathlib.Path(os.environ["QWEN3_MODEL_DIR"])
        prompt_ids = TEXT.chat_ids(self.tokenizer, [{"role": "user", "content": "Bonjour"}])
        with tempfile.TemporaryDirectory(prefix="m03-text-") as temp_dir:
            runtime = pathlib.Path(temp_dir) / "sm120-run"
            expected_ids = ",".join(map(str, prompt_ids))
            runtime.write_text(textwrap.dedent(f"""\
                #!/bin/sh
                [ "$#" -eq 6 ] || exit 17
                [ "$2" = "--ids" ] || exit 17
                [ "$3" = "{expected_ids}" ] || exit 17
                [ "$4" = "--generate" ] || exit 17
                [ "$5" = "1" ] || exit 17
                [ "$6" = "--json" ] || exit 17
                printf '%s\\n' '{{"generated_ids":[81581]}}'
            """), encoding="utf-8")
            runtime.chmod(runtime.stat().st_mode | stat.S_IXUSR)
            child_env = os.environ.copy()
            child_env.update({
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            })
            result = subprocess.run(
                [sys.executable, str(TEXT_TOOL), "generate", str(model_dir),
                 "--message", "Bonjour", "--generate", "1", "--runtime", str(runtime)],
                capture_output=True,
                text=True,
                env=child_env,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["prompt_ids"], prompt_ids)
        self.assertEqual(payload["generated_ids"], [81581])
        self.assertEqual(payload["text"], "Bonjour")

    def test_cli_preserves_runtime_ids_outside_tokenizer_vocabulary(self):
        model_dir = pathlib.Path(os.environ["QWEN3_MODEL_DIR"])
        with tempfile.TemporaryDirectory(prefix="m03-text-") as temp_dir:
            runtime = pathlib.Path(temp_dir) / "sm120-run"
            runtime.write_text(
                "#!/bin/sh\nprintf '%s\\n' '{\"generated_ids\":[151935]}'\n",
                encoding="utf-8",
            )
            runtime.chmod(runtime.stat().st_mode | stat.S_IXUSR)
            child_env = os.environ.copy()
            child_env.update({
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            })
            result = subprocess.run(
                [sys.executable, str(TEXT_TOOL), "generate", str(model_dir),
                 "--ids", "19", "--generate", "1", "--runtime", str(runtime)],
                capture_output=True,
                text=True,
                env=child_env,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["generated_ids"], [151935])
        self.assertIsNone(payload["text"])
        self.assertIn("outside tokenizer vocabulary", payload["decode_error"])


if __name__ == "__main__":
    unittest.main()
