"""Collect fixed search evidence once and replay identical snapshots in every mode."""

import copy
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
    code = [Path(__file__), Path(__file__).with_name('tools.py'),
            Path(__file__).parents[1] / 'retrieval' / 'pages.py',
            Path(__file__).parents[1] / 'retrieval' / 'serper.py']
    config = {'manifest_hash': digest(records), 'reader': reader_settings(),
              'implementation': {str(p.relative_to(Path(__file__).parents[1])): file_digest(p) for p in code}}
    config_path = checkpoint / 'config.json'
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError('Evidence inputs or method changed; use another output path')
    if output.exists() and not config_path.is_file():
        raise ValueError('Output exists without evidence checkpoints; use another output path')
    checkpoint.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    saved = {}
    paths = {r['sample_id']: checkpoint / (digest(r['sample_id']) + '.json') for r in records}
    for record in records:
        path = paths[record['sample_id']]
        if path.is_file():
            snapshot = json.loads(path.read_text())
            if snapshot['input_hash'] != digest(record):
                raise ValueError('Evidence checkpoint differs from the input sample')
            saved[record['sample_id']] = snapshot
    pending = [r for r in records if r['sample_id'] not in saved]
    for record in pending[:max_new_samples]:
        try:
            observation, trace = search_evidence(record['claim'][:500], cache_root, 'fixed-search')
        except Exception as exc:
            raise RuntimeError(f"Search failed for {record['sample_id']}; repeat the command to resume") from exc
        snapshot = {'sample_id': record['sample_id'], 'input_hash': digest(record),
                    'observation': observation, 'trace': trace}
        write_json(paths[record['sample_id']], snapshot)
        saved[record['sample_id']] = snapshot
        print(f"freeze-evidence: {len(saved)}/{len(records)} {record['sample_id']}", flush=True)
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
            'complete': complete, 'output': str(output) if complete else None,
            'checkpoint_dir': str(checkpoint),
            'pages_read': sum(s.get('read_status') == 'read' for v in saved.values()
                              for s in v['observation'].get('sources', [])),
            'page_errors': sum(s.get('read_status') == 'failed' for v in saved.values()
                               for s in v['observation'].get('sources', []))}
