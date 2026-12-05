#!/usr/bin/env python3
"""Build and inspect the SQLite view of the versioned research registers."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3

KNOWLEDGE = Path(__file__).resolve().parents[1] / 'knowledge'
STATES = ('Pending', 'Running', 'Blocked', 'Escalated', 'Review', 'Validated', 'Completed')
TABLES = {
    'tasks': ('task_id', 'agent', 'state', 'checkpoint', 'next_action'),
    'sources': ('source_id', 'category', 'url', 'branch', 'commit', 'observed_utc', 'license', 'storage', 'evidence'),
    'coverage': ('source_id', 'level', 'report', 'scope', 'next_action'),
    'escalations': ('timestamp', 'task_id', 'from_model', 'to_model', 'state', 'checkpoint', 'result'),
    'compatibility': ('id', 'record'),
    'techniques': ('id', 'record'),
}


def load_entries():
    entries = {}
    for table, columns in TABLES.items():
        if table in ('compatibility', 'techniques'):
            with (KNOWLEDGE / f'{table}.json').open(encoding='utf-8') as stream:
                records = json.load(stream)
            if not isinstance(records, list):
                raise ValueError(f'{table}: expected a JSON list')
            rows = [(record['id'], json.dumps(record, sort_keys=True, ensure_ascii=False)) for record in records]
        else:
            with (KNOWLEDGE / f'{table}.tsv').open(encoding='utf-8', newline='') as stream:
                reader = csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
                if tuple(next(reader)) != columns:
                    raise ValueError(f'{table}: unexpected header')
                rows = [tuple(row) for row in reader]
        if any(len(row) != len(columns) for row in rows):
            raise ValueError(f'{table}: unexpected column count')
        if any(not isinstance(row[0], str) or not row[0] for row in rows):
            raise ValueError(f'{table}: missing identifier')
        if len(set(rows if table == 'escalations' else (row[0] for row in rows))) != len(rows):
            raise ValueError(f'{table}: duplicate record')
        if table == 'tasks' and any(row[2] not in STATES for row in rows):
            raise ValueError(f'{table}: invalid state')
        entries[table] = sorted(rows)
    task_ids = {row[0] for row in entries['tasks']}
    if any(row[1] not in task_ids for row in entries['escalations']):
        raise ValueError('escalations: unknown task')
    source_ids = {row[0] for row in entries['sources']}
    if {row[0] for row in entries['coverage']} != source_ids:
        raise ValueError('coverage: expected one row per source')
    return entries


def rebuild(connection, entries):
    with connection:
        connection.execute('BEGIN IMMEDIATE')
        for table, columns in TABLES.items():
            schema = ', '.join(f'"{column}" TEXT NOT NULL' for column in columns)
            constraint = f', PRIMARY KEY ("{columns[0]}")' if table != 'escalations' else ''
            connection.execute(f'CREATE TABLE IF NOT EXISTS {table} ({schema}{constraint})')
            connection.execute(f'DELETE FROM {table}')
            placeholders = ', '.join('?' for _ in columns)
            connection.executemany(f'INSERT INTO {table} VALUES ({placeholders})', entries[table])


def check(connection, entries):
    if connection.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise ValueError('SQLite integrity check failed')
    for table, rows in entries.items():
        observed = sorted(connection.execute(f'SELECT * FROM {table}'))
        if observed != rows:
            raise ValueError(f'{table}: database differs from its versioned register')
    print('OK — ' + ', '.join(f'{table}={len(rows)}' for table, rows in entries.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('rebuild', 'check', 'status'))
    args = parser.parse_args()
    path = KNOWLEDGE / 'registry.sqlite'
    mode = 'rwc' if args.action == 'rebuild' else 'ro'
    try:
        connection = sqlite3.connect(f'{path.as_uri()}?mode={mode}', uri=True)
        try:
            if args.action == 'status':
                rows = connection.execute('SELECT task_id, state, agent, checkpoint, next_action FROM tasks ORDER BY task_id')
                for row in rows:
                    print('\t'.join(row))
                return
            entries = load_entries()
            if args.action == 'rebuild':
                rebuild(connection, entries)
            check(connection, entries)
        finally:
            connection.close()
    except (OSError, sqlite3.Error, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
