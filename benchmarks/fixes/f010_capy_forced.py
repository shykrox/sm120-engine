"""Run pinned CapyFlash with retained forced IDs and optional server-side ID attestation."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

if __package__:
    from .f011_capy_attest import digest, read_forced_ids, validate_history_length
else:
    from f011_capy_attest import digest, read_forced_ids, validate_history_length

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import run_guarded


CAPY = Path("/srv/ai/engines/capy-flash/v0.17.1")
CAPY_SHA = "82945bc7143a7d948f96dd2e890363fc0e80497a5589989963152fcb7ae7d098"
CAPY_SOURCE_PIN = "2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a"
IMAGE = "a5f802e6a598882819d7cf72d3ce69e69fb7724042f6ed6146ce256ab877719c"
PROMPT = "Le calcul est causal. Le calcul est causal."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attest-prompt-tokens", type=int, metavar="N",
                        help="require N prompt IDs and force every published ID, including the final one")
    args = parser.parse_args()
    pack = args.pack.resolve(strict=True)
    ids = args.ids.resolve(strict=True)
    raw_ids = ids.read_bytes()
    out = args.output.resolve()
    attesting = args.attest_prompt_tokens is not None
    name = f"{'f011-attest' if attesting else 'f010-forced'}-{uuid4().hex[:8]}"
    container_options = []
    client_options = ["4"]
    if attesting:
        try:
            validate_history_length(read_forced_ids(raw_ids), args.attest_prompt_tokens)
        except ValueError as error:
            parser.error(str(error))
        if digest(CAPY / "bin/ninfer-serve") != CAPY_SHA:
            parser.error("installed CapyFlash ELF does not match the attestation pin")
        # Avoid relabeling the stable package or model to run this isolated probe.
        container_options = ["--security-opt=label=disable", "-e", "NINFER_QWEN4_TFDUMP_LAYERS=none"]
        client_options = ["--attest-prompt-tokens", str(args.attest_prompt_tokens)]

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dump = out / "dump"
    dump.mkdir()
    if attesting:
        ids = out / "forced-ids.txt"
        ids.write_bytes(raw_ids)

    label = "" if attesting else ",z"
    manifest = out / "manifest.json"
    rc = run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--device", "nvidia.com/gpu=all", *container_options,
        "-v", f"{CAPY}:/opt/capy:ro{label}", "-v", f"{pack.parent}:/models:ro{label}",
        "-v", f"{ROOT / 'benchmarks/mission-11'}:/fixtures:ro{label}",
        "-v", f"{ROOT / 'benchmarks/fixes'}:/f010:ro{label}",
        "-v", f"{ids}:/f010-ids:ro{label}", "-v", f"{dump}:/dump:rw{label}",
        "-e", "LD_LIBRARY_PATH=/opt/capy/lib", "-e", "NINFER_QWEN4_VALIDATION=1",
        "-e", "NINFER_QWEN4_TFDUMP=/dump", "-e", "NINFER_QWEN4_TFDUMP_FORCE=/f010-ids",
        "--entrypoint", "/usr/bin/python3", IMAGE,
        "-B", "/f010/f010_capy_client.py", f"/models/{pack.name}", PROMPT, *client_options,
    ], name, manifest, timeout_seconds=600)

    data = json.loads(manifest.read_text())
    data["forced_ids_sha256"] = hashlib.sha256(raw_ids).hexdigest()
    data["forced_ids"] = raw_ids.decode().split()
    if attesting:
        data["capy_source_pin"] = CAPY_SOURCE_PIN
        data["capy_elf_sha256"] = CAPY_SHA
        data["attested_prompt_tokens"] = args.attest_prompt_tokens
        if rc == 0:
            data["attestation_sha256"] = digest(dump / "attestation.json")
    manifest.write_text(json.dumps(data, indent=2) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
