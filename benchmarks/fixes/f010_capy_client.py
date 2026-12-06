"""Private in-container client for the pinned CapyFlash server."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

if __package__:
    from .f011_capy_attest import attest
else:
    from f011_capy_attest import attest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pack")
parser.add_argument("prompt")
parser.add_argument("count", type=int, nargs="?")
parser.add_argument("--attest-prompt-tokens", type=int)
args = parser.parse_args()
if (args.count is None) == (args.attest_prompt_tokens is None):
    parser.error("provide a completion count or --attest-prompt-tokens")
command = [
    "/opt/capy/bin/ninfer-serve", args.pack, "--tp", "2",
    "--host", "127.0.0.1", "--port", "18080", "--devices", "0,1",
    "--model-id", "qwen4-m11", "--max-context", "512", "--kv-capacity", "512",
    "--kv-dtype", "bf16", "--experts", "resident", "--spec", "off", "--no-vision",
    "--no-reasoning-close-retry",
    "--chat-template", "/fixtures/raw-prompt.jinja",
]
if args.attest_prompt_tokens is None:
    command.append("--no-prefix-reuse")
else:
    dump = Path(os.environ["NINFER_QWEN4_TFDUMP"])
    forced_ids = Path(os.environ["NINFER_QWEN4_TFDUMP_FORCE"])
    command += ["--prefill-miss-dump", str(dump / "prefill-miss"),
                "--prefill-miss-min-tokens", "1", "--prefill-miss-min-match", "0"]
if os.environ.get("NINFER_QWEN4_TFDUMP") or os.environ.get("F010_NO_CUDA_GRAPH"):
    command.append("--no-cuda-graph")
origin = "http://127.0.0.1:18080"


def call(path, body=None):
    if body is None:
        request = Request(origin + path)
    else:
        request = Request(origin + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def complete(prompt, count):
    return call("/v1/chat/completions", {
        "model": "qwen4-m11", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": count, "temperature": 0, "stream": False,
    })


started = time.monotonic()
with subprocess.Popen(command, stdout=sys.stderr) as child:
    try:
        for i in range(120):
            if child.poll() is not None:
                raise RuntimeError(f"CapyFlash startup failed with status {child.returncode}")
            try:
                call("/health")
                break
            except URLError:
                time.sleep(0.5)
        else:
            raise TimeoutError("CapyFlash readiness")
        ready = time.monotonic()
        if args.attest_prompt_tokens is None:
            result = complete(args.prompt, args.count)
            print(json.dumps({"load_s": ready - started, "request_s": time.monotonic() - ready,
                              "prompt": args.prompt, "result": result}, ensure_ascii=False))
        else:
            evidence = attest(forced_ids, args.prompt, args.attest_prompt_tokens, dump, complete)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

if args.attest_prompt_tokens is not None:
    encoded = json.dumps(evidence, indent=2)
    with (dump / "attestation.json").open("x", encoding="utf-8") as output:
        output.write(encoded + "\n")
    print(encoded)
