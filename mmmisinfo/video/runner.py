"""Resumable baseline, unified, and routed video evaluation."""

import json
import re
import time
from pathlib import Path

from ..benchmark.prompts import _read_skill, _skill_path, _skill_version, use_skill_version
from ..benchmark.runner import RateLimiter
from ..benchmark.soclaas import SoCLaaSClient, load_env_file
from .client import PacedClient
from .data import digest, file_digest, model_input, read_rows
from .prompts import instructions, input_text, router_instructions
from .routing import parse_decision, validate_route
from .tools import available_tools, execute_tools, search_evidence


def references_for(record, observations, frames):
    refs = {frame['reference']: {'visual', 'on_screen_text'} for frame in frames}
    for name in ('transcript', 'ocr'):
        if record.get(name) and record[name].get('text', '').strip():
            refs[record[name]['reference']] = {'speech'} if name == 'transcript' else {'on_screen_text'}
    refs.update({item['reference']: {'external'} for item in record.get('evidence', [])})
    for observation in observations:
        if not observation.get('error'):
            channels = {'inspect_clip': {'visual', 'on_screen_text'}, 'read_text': {'on_screen_text'},
                        'transcribe_audio': {'speech'}, 'search': {'external'}}
            # A search response is a container, not a source. Empty searches and
            # empty transcripts must never become citable evidence.
            if observation['tool'] != 'search' and (observation.get('text', '').strip()
                                                     or observation.get('frames')):
                refs[observation['reference']] = channels[observation['tool']]
            refs.update({source['reference']: {'external'} for source in observation.get('sources', [])})
    return refs


def validate_records(records):
    if not records:
        raise ValueError('Input manifest is empty')
    ids = [r['sample_id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated sample IDs')
    hashes = {}
    for record in records:
        if record.get('expected_verdict') not in ('real', 'fake'):
            raise ValueError('Expected decision must be real or fake')
        if not isinstance(record.get('claim'), str) or not record['claim'].strip():
            raise ValueError('Missing claim')
        if re.search(r"['\"],\s*the news audio is\s*['\"]", record['claim'], re.IGNORECASE):
            raise ValueError('Claim contains an embedded transcript; run repair-inputs before inference')
        if not 1 <= len(record['frames']) <= 64:
            raise ValueError('Each record needs 1 to 64 ordered frames')
        refs = [frame['reference'] for frame in record['frames']]
        for key in ('transcript', 'ocr'):
            if record.get(key):
                refs.append(record[key]['reference'])
        refs.extend(item['reference'] for item in record.get('evidence', []))
        if len(refs) != len(set(refs)) or any(not isinstance(ref, str) or not ref for ref in refs):
            raise ValueError('Input references must be unique non-empty strings')
        paths = [frame['path'] for frame in record['frames']]
        if record.get('video_path'):
            paths.append(record['video_path'])
        for path in paths:
            if path not in hashes:
                hashes[path] = file_digest(path)
    return hashes


def summarize(records, rows):
    by_id = {row['sample_id']: row for row in rows}
    scored = [(r['expected_verdict'], by_id.get(r['sample_id'], {}).get('decision', {}).get('verdict'))
              for r in records if r['sample_id'] in by_id]
    per_class = {}
    for value in ('real', 'fake'):
        tp = sum(expected == value and predicted == value for expected, predicted in scored)
        fp = sum(expected != value and predicted == value for expected, predicted in scored)
        fn = sum(expected == value and predicted != value for expected, predicted in scored)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[value] = {'precision': precision, 'recall': recall, 'f1': f1}
    correct = sum(a == b for a, b in scored)
    unresolved = sum(row.get('decision', {}).get('forced_choice', False) for row in by_id.values())
    return {'examples': len(records), 'completed': len(by_id), 'pending': len(records) - len(by_id),
            'complete': len(by_id) == len(records), 'unresolved_decisions': unresolved,
            'errors': sum(bool(row.get('error')) for row in by_id.values()),
            'tool_errors': sum(bool(o.get('error')) for row in by_id.values()
                               for o in row.get('tool_observations', [])),
            'accuracy': correct / len(scored) if scored else None,
            'macro_f1': sum(v['f1'] for v in per_class.values()) / 2 if scored else None,
            'full_manifest_accuracy': correct / len(records) if records else None,
            'per_class': per_class,
            'scoring': 'Completed examples only; saved errors count as incorrect. Pending examples are excluded.'}


def run(records, output_dir, condition='unified', model='qwen3-vl:32b', router_model=None,
        cache_root='data/video/cache', allow_search=False, allow_asr=False, allow_ocr=False,
        asr_model='whisper-large-v3', max_tools=3, rpm=2, max_tokens=1800,
        max_new_samples=None, client=None, router_client=None, dry_run=False, with_search=False,
        skill_version=None):
    load_env_file()
    with use_skill_version(skill_version):
        return _run(records, output_dir, condition, model, router_model, cache_root,
                    allow_search, allow_asr, allow_ocr, asr_model, max_tools, rpm,
                    max_tokens, max_new_samples, client, router_client, dry_run, with_search)


def _run(records, output_dir, condition, model, router_model, cache_root,
         allow_search, allow_asr, allow_ocr, asr_model, max_tools, rpm,
         max_tokens, max_new_samples, client, router_client, dry_run, with_search):
    if condition not in ('baseline', 'unified', 'routed') or not 0 <= max_tools <= 6:
        raise ValueError('Invalid condition or tool budget')
    if rpm <= 0 or max_tokens < 1 or (max_new_samples is not None and max_new_samples < 1):
        raise ValueError('RPM, output tokens, and sample limit must be positive')
    media_hashes = validate_records(records)
    router_model = router_model or model
    # Include executable code and skill contents so resume cannot mix methods.
    code_paths = list(Path(__file__).parent.glob('*.py')) + [
        Path(__file__).parents[1] / 'benchmark' / 'prompts.py',
        Path(__file__).parents[1] / 'benchmark' / 'soclaas.py',
        Path(__file__).parents[1] / 'retrieval' / 'serper.py']
    config = {'condition': condition, 'model': model, 'router_model': router_model,
              'manifest_hash': digest(records), 'media_hashes': media_hashes,
              'skill_version': _skill_version(),
              'skills': {name: digest(_read_skill(name))
                         for name in ('unified', 'router', 'textual', 'visual', 'cross_modal')},
              'skill_files': {name: str(_skill_path(name))
                             for name in ('unified', 'router', 'textual', 'visual', 'cross_modal')},
              'implementation': {str(path.relative_to(Path(__file__).parents[1])): file_digest(path)
                                 for path in code_paths},
              'allow_search': allow_search, 'allow_asr': allow_asr, 'allow_ocr': allow_ocr,
              'with_search': with_search,
              'asr_model': asr_model, 'max_tools': max_tools, 'max_tokens': max_tokens,
              'temperature': 0, 'rpm': rpm}
    root = Path(output_dir)
    config_path = root / f'{condition}_config.json'
    output = root / f'{condition}.jsonl'
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError('Run inputs, method, or settings changed; use another output directory')
    prior = read_rows(output) if output.is_file() else []
    if prior and not config_path.is_file():
        raise ValueError('Saved responses have no run configuration')
    current_ids = {r['sample_id'] for r in records}
    if any(r['sample_id'] not in current_ids for r in prior):
        raise ValueError('Saved responses contain unknown samples')
    done = {row['sample_id'] for row in prior}
    pending = [r for r in records if r['sample_id'] not in done]
    if dry_run:
        return {'examples': len(records), 'pending': len(pending), 'condition': condition,
                'skill_version': _skill_version(),
                'max_model_calls_per_sample': 2 + max_tools if condition == 'routed' else 1,
                'fixed_search_queries_per_sample': 1 if with_search else 0,
                'available_tools': sorted(set(t for r in records for t in available_tools(
                    r, allow_search, allow_asr, allow_ocr)))}
    root.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))
    if not pending:
        return summarize(records, prior)
    base = client or SoCLaaSClient(model=model, max_retries=0, timeout=180)
    router = router_client or (base if router_model == model else SoCLaaSClient(
        model=router_model, max_retries=0, timeout=180))

    if base.model != model or router.model != router_model:
        raise ValueError('Client model differs from the run configuration')
    limiter = RateLimiter(rpm)
    base, router = PacedClient(base, limiter), PacedClient(router, limiter)
    for record in pending[:max_new_samples]:
        saved = {'sample_id': record['sample_id'], 'source_video_id': record['source_video_id'],
                 'expected_verdict': record['expected_verdict'], 'model': model,
                 'skill_version': _skill_version(),
                 'condition': condition, 'input_hash': digest(model_input(record)),
                 'decision': {}, 'route': None, 'tool_observations': [],
                 'tool_traces': [], 'api_responses': {}, 'error': None}
        started = time.monotonic()
        try:
            route, observations, extra = None, [], []
            if with_search:
                try:
                    observation, trace = search_evidence(record['claim'][:500], cache_root, 'fixed-search')
                    observations.append(observation)
                    saved['tool_traces'].append(trace)
                except Exception as exc:
                    observations.append({'reference': 'fixed-search', 'tool': 'search',
                                         'error': f'{type(exc).__name__}: {exc}',
                                         'scope': 'Search failed; no evidence was retrieved.'})
            saved['tool_observations'] = observations
            if condition == 'routed':
                tools = available_tools(record, allow_search, allow_asr, allow_ocr) if max_tools else []
                saved['router_prompt'] = input_text(record, observations)
                saved['router_instructions'] = router_instructions(tools, max_tools)
                reply = router.chat_media(saved['router_prompt'], record['frames'],
                                           saved['router_instructions'], max_tokens=max_tokens)
                saved['api_responses']['router'] = reply
                route = validate_route(router.text_from_chat_response(reply), tools, record, max_tools)
                saved['route'] = route
                acquired, extra, traces = execute_tools(route, record, base, cache_root, asr_model)
                observations.extend(acquired)
                saved['tool_traces'].extend(traces)
            saved['tool_observations'] = observations
            saved['extra_frames'] = extra
            frames = record['frames'] + extra
            saved['verifier_prompt'] = input_text(record, observations, route)
            saved['verifier_instructions'] = instructions(condition, route)
            reply = base.chat_media(saved['verifier_prompt'], frames,
                                     saved['verifier_instructions'], max_tokens=max_tokens)
            saved['api_responses']['verifier'] = reply
            saved['raw_response'] = base.text_from_chat_response(reply)
            saved['decision'] = parse_decision(
                saved['raw_response'], references_for(record, observations, frames),
                selected_skills=route['selected_skills'] if condition == 'routed' else None)
        except Exception as exc:
            saved['error'] = f'{type(exc).__name__}: {exc}'[:1500]
        saved['runtime_seconds'] = round(time.monotonic() - started, 3)
        with output.open('a') as stream:
            stream.write(json.dumps(saved, ensure_ascii=False) + '\n')
        prior.append(saved)
        result = summarize(records, prior)
        (root / f'{condition}_summary.json').write_text(json.dumps(result, indent=2))
        print(f"{condition}: {result['completed']}/{len(records)} {record['sample_id']} "
              f"{saved['decision'].get('verdict') or saved['error']} "
              f"{saved['decision'].get('verification_status', '')}", flush=True)
    return summarize(records, prior)
