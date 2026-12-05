#!/usr/bin/env python3
"""Verify local source pins and Markdown GitHub permalinks against their Git objects."""

import csv
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(
    r'https://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/(?:blob|tree)/'
    r'(?P<sha>[0-9a-f]{40})/(?P<path>[^\s#)]+)(?:#L(?P<start>\d+)(?:-L(?P<end>\d+))?)?'
)
DOC_FOLDERS = ('audit', 'hardware', 'reports', 'sources', 'design', 'benchmarks', 'agents', 'knowledge')


def git(path, *args):
    return subprocess.run(['git', '-C', str(path), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def local_repositories():
    with (ROOT / 'knowledge' / 'sources.tsv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    repositories = {}
    for row in rows:
        path = Path(row['storage'])
        if path.is_absolute():
            # Existing local checkouts have independent lifecycle and may be off-host on restore.
            if not path.is_dir():
                continue
        elif row['storage'].startswith('sources/'):
            path = ROOT / path
            commit = git(path, 'rev-parse', '--verify', 'refs/audit/pinned').decode().strip()
            if commit != row['commit']:
                raise ValueError(f'{path.relative_to(ROOT)}: unexpected pin {commit}')
        else:
            continue
        repo = row['url'].removeprefix('https://github.com/').lower()
        repositories[repo, row['commit']] = path
    return repositories


def verify():
    repositories = local_repositories()
    inspected = set()
    remote = set()
    errors = []
    docs = sorted(path for folder in DOC_FOLDERS for path in (ROOT / folder).rglob('*.md')
                  if not any(parent in path.parents for parent in repositories.values()))
    for document in docs:
        for link in LINK.finditer(document.read_text(encoding='utf-8')):
            key = (link['repo'].lower(), link['sha'])
            repo = repositories.get(key)
            if repo is None:
                remote.add(link[0])
                continue
            if link[0] in inspected:
                continue
            inspected.add(link[0])
            path = unquote(link['path']).rstrip('/')
            spec = f'{link["sha"]}:{path}'
            try:
                git(repo, 'cat-file', '-e', spec)
                if link['start'] is not None:
                    contents = git(repo, 'show', spec)
                    start = int(link['start'])
                    end = int(link['end'] or start)
                    if not 1 <= start <= end <= len(contents.splitlines()):
                        raise ValueError('line range exceeds blob bounds')
            except (subprocess.CalledProcessError, ValueError):
                errors.append(f'{document.relative_to(ROOT)}: invalid reference {link[0]}')
    print(f'{len(repositories)} local revisions, {len(inspected)} verified links, '
          f'{len(remote)} links without local revision, {len(errors)} invalid links')
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == '__main__':
    try:
        sys.exit(verify())
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        sys.exit(str(error))
