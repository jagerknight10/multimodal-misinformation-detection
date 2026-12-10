"""Collect fixed search evidence once and replay identical snapshots in every mode."""

import copy
import errno
import json
from pathlib import Path

from ..benchmark.soclaas import load_env_file
from ..retrieval.pages import reader_settings
from .data import digest, file_digest, read_rows, write_json, write_rows
from .tools import search_evidence


def freeze_evidence(records, output, cache_root='data/video/cache', max_new_samples=None):
    """Checkpoint each sample atomically; publish the manifest only when complete."""
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Evidence input must contain unique sample IDs')
    if max_new_samples is not None and max_new_samples < 1:
        raise ValueError('Sample limit must be positive')
    if any('frozen_search' in r for r in records):
        raise ValueError('Use the prepared manifest without frozen search evidence')
    load_env_file()
    output = Path(output)
    checkpoint = output.parent / (output.stem + '_evidence')
    # Retry/collection control changes do not alter retrieved evidence. Keep the
    # search and page-reading implementations pinned for checkpoint compatibility.
    code = [Path(__file__).with_name('tools.py'),
            Path(__file__).parents[1] / 'retrieval' / 'pages.py',
            Path(__file__).parents[1] / 'retrieval' / 'serper.py']
    config = {'manifest_hash': digest(records), 'reader': reader_settings(),
              'implementation': {str(p.relative_to(Path(__file__).parents[1])): file_digest(p) for p in code}}
    config_path = checkpoint / 'config.json'
    if config_path.is_file():
        previous = json.loads(config_path.read_text())
        # Earlier checkpoints also fingerprinted this collector. Retain their
        # snapshots when only collection failure handling has changed.
        previous['implementation'].pop('video/evidence.py', None)
        if previous != config:
            raise ValueError('Evidence inputs or method changed; use another output path')
    if output.exists() and not config_path.is_file():
        raise ValueError('Output exists without evidence checkpoints; use another output path')
    checkpoint.mkdir(parents=True, exist_ok=True)
    saved = {}
    paths = {r['sample_id']: checkpoint / (digest(r['sample_id']) + '.json') for r in records}
    for record in records:
        path = paths[record['sample_id']]
        if path.is_file():
            snapshot = json.loads(path.read_text())
            if snapshot['input_hash'] != digest(record):
                raise ValueError('Evidence checkpoint differs from the input sample')
            if snapshot['observation'].get('query') != record['claim'][:500]:
                raise ValueError('Evidence checkpoint query differs from the claim')
            saved[record['sample_id']] = snapshot
    write_json(config_path, config)
    pending = [r for r in records if r['sample_id'] not in saved]
    errors = []
    error_path = output.with_suffix('.evidence_errors.jsonl')
    for record in pending[:max_new_samples]:
        print(f"freeze-evidence: requesting {record['sample_id']}", flush=True)
        try:
            observation, trace = search_evidence(record['claim'][:500], cache_root, 'fixed-search')
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise
            errors.append({'sample_id': record['sample_id'], 'source_video_id': record['source_video_id'],
                           'query': record['claim'][:500], 'stage': 'search',
                           'error': f'{type(exc).__name__}: {exc}'[:1500]})
            write_rows(error_path, errors)
            print(f"freeze-evidence: {len(saved)}/{len(records)} {record['sample_id']} ERROR: {exc}", flush=True)
            continue
        snapshot = {'sample_id': record['sample_id'], 'input_hash': digest(record),
                    'observation': observation, 'trace': trace}
        write_json(paths[record['sample_id']], snapshot)
        saved[record['sample_id']] = snapshot
        print(f"freeze-evidence: {len(saved)}/{len(records)} {record['sample_id']}", flush=True)
    write_rows(error_path, errors)
    complete = len(saved) == len(records)
    if complete:
        frozen = []
        for record in records:
            row = copy.deepcopy(record)
            snapshot = saved[record['sample_id']]
            row['frozen_search'] = {key: snapshot[key] for key in ('observation', 'trace')}
            frozen.append(row)
        if output.exists() and read_rows(output) != frozen:
            raise ValueError('Output already contains other frozen inputs')
        if not output.exists():
            write_rows(output, frozen)
    return {'examples': len(records), 'completed': len(saved), 'pending': len(records) - len(saved),
            'errors': len(errors), 'error_report': str(error_path),
            'complete': complete, 'output': str(output) if complete else None,
            'checkpoint_dir': str(checkpoint),
            'pages_read': sum(s.get('read_status') == 'read' for v in saved.values()
                              for s in v['observation'].get('sources', [])),
            'page_errors': sum(s.get('read_status') == 'failed' for v in saved.values()
                               for s in v['observation'].get('sources', []))}
