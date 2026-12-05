#!/usr/bin/env bash
set -euo pipefail
engine="$(cd "$(dirname "$0")/.." && pwd)"
exec podman run --rm --name "m03-build-$$" --network=none --pull=never --read-only \
    -v "$engine:/src:z" -w /src --entrypoint make \
    711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60 "$@"
