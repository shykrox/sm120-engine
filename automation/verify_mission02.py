#!/usr/bin/env python3
"""Verify the source and lifecycle evidence of each Mission 02 GPU run."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments' / 'mission-02'


def git_blob(object_ref):
    result = subprocess.run(['git', 'show', object_ref], cwd=ROOT, capture_output=True, check=False)
    return result.stdout if result.returncode == 0 else None


def alternative_pins():
    with (RESULTS / 'source-provenance.tsv').open(newline='') as stream:
        return {run: row for row in csv.DictReader(stream, delimiter='\t') for run in row['runs'].split(',')}


def exact_source(manifest, directory, historical):
    snapshot = manifest.get('source_snapshot')
    if snapshot:
        return (directory / snapshot).read_bytes()
    current = git_blob(f"{manifest['git_head']}:{manifest['source']}")
    if current is not None:
        return current
    alternative = historical.get(directory.name)
    if alternative is None or alternative['source_sha256'] != manifest['source_sha256']:
        return None
    pin = alternative['exact_git_blob']
    if pin.startswith('file:'):
        return (RESULTS / pin.removeprefix('file:')).read_bytes()
    return git_blob(pin)


def main():
    history = alternative_pins()
    errors = []
    manifests = sorted(RESULTS.glob('*/manifest.json'))
    for path in manifests:
        manifest = json.loads(path.read_text())
        source = exact_source(manifest, path.parent, history)
        mismatched = source is None or hashlib.sha256(source).hexdigest() != manifest['source_sha256']
        if mismatched:
            errors.append(f'{path.parent.name}: source digest unavailable or different')
        if not manifest['temporary_removed'] or set(manifest['container_names']) != {
                key for key, removed in manifest['containers_removed'].items() if removed}:
            errors.append(f'{path.parent.name}: cleanup not evidenced by manifest')
        if manifest['services_before'] != manifest['services_after']:
            errors.append(f'{path.parent.name}: stable services differ in the manifest')
    if not manifests:
        errors.append('No run manifests found.')
    print(f'{len(manifests)} GPU manifests, {len(errors)} mismatches in source/lifecycle evidence.')
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
