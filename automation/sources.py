#!/usr/bin/env python3
"""Resolve public GitHub candidates and materialize chosen immutable source commits."""

import argparse
import concurrent.futures
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / 'sources' / 'candidates.tsv'
REGISTRY = ROOT / 'knowledge' / 'sources.tsv'
GIB = 1024 ** 3
CATEGORIES = {'engines', 'kernels', 'experimental', 'quantization', 'papers'}
SLUG = re.compile(r'[a-z0-9][a-z0-9.-]*\Z')
GITHUB_REPO = re.compile(r'[\w.-]+/[\w.-]+\Z', re.ASCII)
SHA = re.compile(r'[0-9a-f]{40}\Z')
COLUMNS = ('source_id', 'category', 'url', 'branch', 'commit', 'observed_utc', 'license', 'storage', 'evidence')
GIT = ['git', '-c', 'protocol.allow=never', '-c', 'protocol.https.allow=always',
       '-c', 'core.hooksPath=/dev/null', '-c', 'credential.helper=']


def git(*args, timeout=30, file_limit=None):
    command = [*GIT, *args]
    if file_limit is not None:
        resource_tool = shutil.which('prlimit')
        if resource_tool is None:
            raise ValueError('prlimit needed for bounded source acquisition')
        _, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
        if hard_limit != resource.RLIM_INFINITY:
            file_limit = min(file_limit, hard_limit)
        command = [resource_tool, f'--fsize={file_limit}:{file_limit}', '--', *command]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'},
                          text=True, timeout=timeout).stdout


def read_tsv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t', quoting=csv.QUOTE_NONE))


def validate_key(row):
    if row['category'] not in CATEGORIES or not SLUG.fullmatch(row['source_id']):
        raise ValueError(f'Invalid category or identifier for {row["source_id"]}')


def github_repository(repository):
    with urllib.request.urlopen(f'https://api.github.com/repos/{repository}', timeout=10) as response:
        if not response.url.startswith('https://api.github.com/'):
            raise ValueError('Unexpected metadata endpoint')
        return json.load(response)


def discover_one(row):
    validate_key(row)
    repository = row['repository']
    if not GITHUB_REPO.fullmatch(repository):
        raise ValueError(f'Invalid GitHub repository: {repository}')
    license_id = 'unverified'
    notes = []
    try:
        metadata = github_repository(repository)
    except (OSError, ValueError) as error:
        notes.append(f'API metadata unavailable ({type(error).__name__})')
    else:
        repository = metadata['full_name']
        if not GITHUB_REPO.fullmatch(repository):
            raise ValueError('Invalid canonical repository name')
        license_id = (metadata.get('license') or {}).get('spdx_id') or 'unverified'
        if metadata.get('archived'):
            notes.append('archived')
        if metadata.get('fork'):
            parent = (metadata.get('parent') or {}).get('full_name', '?')
            notes.append(f'fork of {parent}')
    url = f'https://github.com/{repository}'
    refs = git('ls-remote', '--symref', f'{url}.git', 'HEAD').splitlines()
    branch = next((line.split('\t', 1)[0].removeprefix('ref: refs/heads/') for line in refs
                   if line.startswith('ref: refs/heads/') and line.endswith('\tHEAD')), '')
    commit = next((line.split('\t', 1)[0] for line in refs if line.endswith('\tHEAD')
                   and SHA.fullmatch(line.split('\t', 1)[0])), '')
    if not (commit and branch):
        raise ValueError('Missing default branch or HEAD commit')
    evidence = 'git ls-remote --symref HEAD; SPDX from repository metadata; pinned license review pending'
    if notes:
        evidence += '; ' + ', '.join(notes)
    return (*[row[key] for key in ('source_id', 'category')], url, branch, commit,
            datetime.now(timezone.utc).isoformat(timespec='seconds'), license_id, 'remote', evidence)


def discover(selected):
    rows = read_tsv(SEEDS)
    if len({row['source_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate IDs in candidates')
    if set(selected) - {row['source_id'] for row in rows}:
        raise ValueError('Unknown candidate ID')
    if selected:
        rows = [row for row in rows if row['source_id'] in selected]
    writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n', quoting=csv.QUOTE_NONE)
    writer.writerow(COLUMNS)
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [(row['source_id'], executor.submit(discover_one, row)) for row in rows]
        for source_id, future in futures:
            try:
                writer.writerow(future.result())
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                failures += 1
                detail = getattr(error, 'stderr', '') or str(error)
                print(f'{source_id}: {detail.strip()}', file=sys.stderr)
    return int(bool(failures))


def local_destination(row):
    validate_key(row)
    return ROOT / 'sources' / row['category'] / row['source_id']


def index(row):
    destination = local_destination(row)
    commit = git('-C', str(destination), 'rev-parse', '--verify', 'refs/audit/pinned').strip()
    if commit != row['commit']:
        raise ValueError(f'Commit mismatch at {destination}')
    timestamp = git('-C', str(destination), 'show', '-s', '--format=%cI', commit).strip()
    tracked = git('-C', str(destination), 'ls-tree', '-r', '--name-only', commit).splitlines()
    terms = re.compile(r'sm12[01]|nvfp4|blockscaled|speculat|dflash|kv_cache|paged|all_reduce|allreduce|licen[sc]|notice', re.I)
    for path in tracked:
        if terms.search(path):
            print(row['source_id'], commit, timestamp, path, sep='\t')


def list_branches(row):
    url = row['url'].removeprefix('https://github.com/')
    if not GITHUB_REPO.fullmatch(url) or url == row['url']:
        raise ValueError('Branch inventory requires a public GitHub source')
    for line in git('ls-remote', '--branches', f'{row["url"]}.git').splitlines():
        commit, ref = line.split('\t', 1)
        print(row['source_id'], ref, commit, sep='\t')


def fetch(row):
    destination = local_destination(row)
    commit = row['commit']
    url = row['url'].removeprefix('https://github.com/')
    if not SHA.fullmatch(commit) or not GITHUB_REPO.fullmatch(url) or url == row['url']:
        raise ValueError('Fetch requires a pinned public GitHub source')
    source_bytes = sum(path.stat().st_blocks * 512 for category in CATEGORIES
                       for path in (ROOT / 'sources' / category).rglob('*') if path.is_file())
    # Keep headroom for pack indexes, refs, and filesystem block allocation.
    pack_limit = min(4 * GIB - source_bytes, shutil.disk_usage(ROOT).free - 45 * GIB) - 128 * 1024 ** 2
    if pack_limit <= 0:
        raise ValueError('Source budget or filesystem free-space floor reached')
    if destination.is_symlink():
        raise ValueError(f'Refusing symbolic link {destination}')
    if not destination.exists():
        destination.mkdir(parents=True)
        git('init', '--bare', str(destination))
        git('-C', str(destination), 'remote', 'add', 'origin', f'{row["url"]}.git')
    if git('-C', str(destination), 'rev-parse', '--is-bare-repository').strip() != 'true':
        raise ValueError(f'Expected an existing bare repository at {destination}')
    if git('-C', str(destination), 'remote', 'get-url', 'origin').strip() != f'{row["url"]}.git':
        raise ValueError(f'Origin mismatch at {destination}')
    try:
        observed = git('-C', str(destination), 'rev-parse', '--verify', 'refs/audit/pinned').strip()
    except subprocess.CalledProcessError:
        observed = ''
    if observed and observed != commit:
        raise ValueError(f'{destination} has a different pinned commit. Preserve it and create a distinct source ID.')
    if not observed:
        git('-C', str(destination), '-c', 'fetch.unpackLimit=1', 'fetch', '--depth=1', '--no-tags', 'origin',
            f'{commit}:refs/audit/pinned', timeout=150, file_limit=pack_limit)
        observed = git('-C', str(destination), 'rev-parse', '--verify', 'refs/audit/pinned').strip()
    if observed != commit:
        raise ValueError('Fetched commit does not match the registry')
    print(destination.relative_to(ROOT), observed, sep='\t')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    discover_command = commands.add_parser('discover', help='print proposed TSV rows, without modifying the registry')
    discover_command.add_argument('source_ids', nargs='*')
    fetch_command = commands.add_parser('fetch', help='fetch selected pinned IDs into bare repositories')
    fetch_command.add_argument('source_ids', nargs='+')
    index_command = commands.add_parser('index', help='list useful tracked paths and commit dates from local pins')
    index_command.add_argument('source_ids', nargs='+')
    refs_command = commands.add_parser('refs', help='list live public branches for selected IDs')
    refs_command.add_argument('source_ids', nargs='+')
    args = parser.parse_args()
    if args.action == 'discover':
        return discover(args.source_ids)
    rows = {row['source_id']: row for row in read_tsv(REGISTRY)}
    unknown_ids = set(args.source_ids) - rows.keys()
    if unknown_ids:
        parser.error(f'Unknown source IDs: {", ".join(sorted(unknown_ids))}')
    action = {'fetch': fetch, 'index': index, 'refs': list_branches}[args.action]
    directory = os.open(ROOT / 'sources', os.O_RDONLY)
    try:
        if args.action == 'fetch':
            fcntl.flock(directory, fcntl.LOCK_EX)
        if args.action == 'index':
            print('source_id\tcommit\tcommit_date\tpath')
        if args.action == 'refs':
            print('source_id\tref\tcommit')
        for source_id in args.source_ids:
            try:
                action(rows[source_id])
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                detail = getattr(error, 'stderr', '') or str(error)
                parser.exit(1, f'{source_id}: {detail.strip()}\n')
    finally:
        os.close(directory)
    return 0


if __name__ == '__main__':
    sys.exit(main())
