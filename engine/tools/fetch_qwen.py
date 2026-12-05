"""Acquire the pinned official checkpoint, verifying Hugging Face object hashes."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen

REV = "b968826d9c46dd6066d109eabc6255188de91218"
REPO = "Qwen/Qwen3-8B"
EXTRAS = {"LICENSE", "config.json", "generation_config.json", "tokenizer.json",
          "tokenizer_config.json", "model.safetensors.index.json"}

def verify_file(src, meta):
    if src.stat().st_size != meta["size"]:
        raise ValueError(f"{src.name}: size mismatch")
    with src.open("rb") as stream:
        if "lfs" in meta:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = meta["lfs"]["oid"]
        else:
            h = hashlib.sha1(f"blob {meta['size']}\0".encode())
            h.update(stream.read())
            digest, expected = h.hexdigest(), meta["oid"]
    if digest != expected:
        raise ValueError(f"{src.name}: hash mismatch")
    return digest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="compare against the versioned pin offline")
    args = parser.parse_args()
    if args.verify_only:
        project = Path(__file__).resolve().parents[2]
        pin = json.loads((project / "reports/mission-03/qwen-source.json").read_text())
        if pin["repo"] != REPO or pin["revision"] != REV:
            raise ValueError("Unexpected checkpoint pin")
        for meta in pin["files"]:
            if Path(meta["path"]).name != meta["path"]:
                raise ValueError("Unexpected checkpoint path")
            digest = verify_file(args.directory / meta["path"], meta)
            print(f"verified {meta['path']} {digest}", flush=True)
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://huggingface.co/api/models/{REPO}/tree/{REV}", timeout=20) as response:
        files = [x for x in json.load(response)
                 if x["path"] in EXTRAS or x["path"].endswith(".safetensors")]
    required = sum(x["size"] for x in files if not (args.directory / x["path"]).is_file())
    if shutil.disk_usage(args.directory).free < required + 10 * 1024**3:
        raise SystemExit("Insufficient capacity for checkpoint and 10 GiB working margin")

    def get(meta):
        target = args.directory / meta["path"]
        if target.name != meta["path"]:
            raise ValueError("Unexpected checkpoint path")
        partial = target.with_name(target.name + ".partial")
        src = target if target.exists() else partial
        if not target.exists() and (not partial.exists() or partial.stat().st_size != meta["size"]):
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "2", "--connect-timeout", "15", "--max-time", "1800",
                            "--continue-at", "-", "--output", str(partial),
                            f"https://huggingface.co/{REPO}/resolve/{REV}/{target.name}"], check=True)
        digest = verify_file(src, meta)
        if src == partial:
            partial.rename(target)
        print(f"verified {target.name} {digest}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(get, files))
    (args.directory / "provenance.json").write_text(json.dumps(
        {"repo": REPO, "revision": REV, "files": files}, indent=2) + "\n")

if __name__ == "__main__":
    main()
