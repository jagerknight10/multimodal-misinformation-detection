"""Validate route requests before any tool runs."""

import json
import math

from .prompts import CHECKS


def json_object(raw):
    text = raw.strip()
    if text.startswith('```'):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != '```':
            raise ValueError('Incomplete JSON fence')
        text = '\n'.join(lines[1:-1])
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected one JSON object')
    return value


def validate_route(raw, available_tools, record, max_tools=3):
    route = json_object(raw)
    selected = route.get('selected_skills')
    if not isinstance(selected, list) or any(not isinstance(s, str) or s not in CHECKS for s in selected):
        raise ValueError('Unknown or invalid check identifiers')
    if len(selected) != len(set(selected)):
        raise ValueError('Repeated check identifier')
    reasons = route.get('route_reasons')
    if not isinstance(reasons, dict) or any(not isinstance(reasons.get(s), str)
                                          or not reasons[s].strip() for s in selected):
        raise ValueError('Each selected check needs a question')
    unresolved = route.get('unresolved_questions', [])
    if not isinstance(unresolved, list) or any(not isinstance(s, str) or not s.strip() for s in unresolved):
        raise ValueError('Invalid unresolved questions')
    if not selected and not unresolved:
        raise ValueError('An empty route needs an unresolved question')
    if route.get('visual_screen') not in ('cue_found', 'no_clear_cue', 'uncertain'):
        raise ValueError('Invalid visual screen')
    requests = route.get('tool_requests', [])
    if not isinstance(requests, list) or len(requests) > max_tools:
        raise ValueError('Tool budget exceeded')
    used = []
    for request in requests:
        if not isinstance(request, dict) or request.get('tool') not in available_tools:
            raise ValueError('Tool is not available')
        name = request['tool']
        if not isinstance(request.get('question'), str) or not request['question'].strip():
            raise ValueError('Tool request needs a question')
        needs = {'inspect_clip': 'visual_detail', 'read_text': 'visible_text',
                 'transcribe_audio': 'spoken_content', 'search': 'external_fact'}
        if request.get('evidence_need') != needs[name]:
            raise ValueError('Requested tool cannot provide the required evidence type')
        if not isinstance(request.get('expected_observation'), str) or not request['expected_observation'].strip():
            raise ValueError('Tool request needs the observation that could resolve its question')
        if name in ('inspect_clip', 'transcribe_audio') and name in used:
            raise ValueError(f'Only one {name} request is allowed')
        used.append(name)
        if name == 'search' and (not isinstance(request.get('query'), str)
                                 or not 1 <= len(request['query'].strip()) <= 500):
            raise ValueError('Search request needs a query of at most 500 characters')
        if name == 'read_text':
            index = request.get('frame_index')
            if type(index) is not int or not 0 <= index < len(record['frames']):
                raise ValueError('Text request has invalid frame index')
        if name == 'inspect_clip':
            start, end = request.get('start_seconds'), request.get('end_seconds')
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end)):
                raise ValueError('Clip request needs finite timestamps')
            if not 0 <= start < end <= record['duration_seconds']:
                raise ValueError('Clip interval is outside the video')
    # Drop unrecognised output fields so no invented verdict becomes a finding.
    return {'visual_screen': route['visual_screen'],
            'visual_cue': str(route.get('visual_cue', ''))[:500],
            'selected_skills': selected,
            'route_reasons': {name: reasons[name] for name in selected},
            'unresolved_questions': unresolved, 'tool_requests': requests}


def parse_decision(raw, references, selected_skills=None):
    decision = json_object(raw)
    if decision.get('verdict') not in ('real', 'fake'):
        raise ValueError('Decision must be real or fake')
    if decision.get('evidence_sufficiency') not in ('sufficient', 'insufficient'):
        raise ValueError('Missing evidence sufficiency')
    for name in ('reason', 'uncertainty'):
        if not isinstance(decision.get(name), str) or not decision[name].strip():
            raise ValueError(f'Missing {name}')
    findings = decision.get('findings')
    if not isinstance(findings, list):
        raise ValueError('Findings must be a list')
    if decision['evidence_sufficiency'] == 'sufficient' and not findings:
        raise ValueError('Sufficient evidence needs a finding')
    for finding in findings:
        if not isinstance(finding, dict) or finding.get('status') not in (
                'supports', 'contradicts', 'insufficient', 'uncertain'):
            raise ValueError('Invalid finding')
        for key in ('claim', 'observation'):
            if not isinstance(finding.get(key), str) or not finding[key].strip():
                raise ValueError(f'Finding needs {key}')
        refs = finding.get('evidence_refs')
        if not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in references for ref in refs):
            raise ValueError('Finding cites an unknown evidence reference')
        if finding['status'] in ('supports', 'contradicts') and not refs:
            raise ValueError('Support or contradiction needs an evidence reference')
        channel = finding.get('channel')
        if channel not in ('visual', 'on_screen_text', 'speech', 'external'):
            raise ValueError('Finding needs an observation channel')
        if isinstance(references, dict) and any(channel not in references[ref] for ref in refs):
            raise ValueError('Evidence reference does not provide the claimed channel')
        if selected_skills is not None and finding.get('specialist') not in selected_skills:
            raise ValueError('Finding is attributed to an unselected specialist')
    if selected_skills is not None and {f.get('specialist') for f in findings} != set(selected_skills):
        raise ValueError('Every selected specialist must return a finding')
    decisive_status = 'contradicts' if decision['verdict'] == 'fake' else 'supports'
    decisive = any(f['status'] == decisive_status for f in findings)
    if decision['evidence_sufficiency'] == 'sufficient' and not decisive:
        raise ValueError('A sufficient decision needs a finding supporting that decision')
    if decision['evidence_sufficiency'] == 'insufficient' and decision['uncertainty'].strip().lower() == 'none':
        raise ValueError('An insufficient decision must state its unresolved uncertainty')
    result = {key: decision[key] for key in ('verdict', 'evidence_sufficiency',
                                            'reason', 'uncertainty', 'findings')}
    result['verification_status'] = ('evidence_based' if decisive and
                                     decision['evidence_sufficiency'] == 'sufficient' else 'unresolved')
    result['forced_choice'] = result['verification_status'] == 'unresolved'
    return result
