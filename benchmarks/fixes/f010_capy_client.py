"""Private in-container client for the pinned CapyFlash server."""
import json
import os
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

pack, prompt, count = sys.argv[1:]
command = [
    "/opt/capy/bin/ninfer-serve", pack, "--tp", "2",
    "--host", "127.0.0.1", "--port", "18080", "--devices", "0,1",
    "--model-id", "qwen4-m11", "--max-context", "512", "--kv-capacity", "512",
    "--kv-dtype", "bf16", "--experts", "resident", "--spec", "off", "--no-vision",
    "--no-prefix-reuse", "--no-reasoning-close-retry",
    "--chat-template", "/fixtures/raw-prompt.jinja",
]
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
        result = call("/v1/chat/completions", {
            "model": "qwen4-m11", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(count), "temperature": 0, "stream": False,
        })
        print(json.dumps({"load_s": ready - started, "request_s": time.monotonic() - ready,
                          "prompt": prompt, "result": result}, ensure_ascii=False))
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
