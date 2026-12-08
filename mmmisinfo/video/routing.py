"""Read final predictions and check executable route requests."""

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
    requests = route.get('tool_requests', [])
    if not isinstance(requests, list) or len(requests) > max_tools:
        raise ValueError('Tool budget exceeded')
    used = []
    for request in requests:
        if not isinstance(request, dict) or request.get('tool') not in available_tools:
            raise ValueError('Tool is not available')
        name = request['tool']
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
    # Notes do not control dispatch and do not need a separate schema.
    # Exclude any provisional verdict: routing is not verification.
    notes = {key: route[key] for key in ('route_reasons', 'visual_screen', 'visual_cue',
                                        'unresolved_questions') if key in route}
    return {**notes, 'selected_skills': list(dict.fromkeys(selected)),
            'tool_requests': requests}


def parse_decision(raw):
    """Read the prediction without grading the model's intermediate reports."""
    decision = json_object(raw)
    verdict = decision.get('verdict')
    if isinstance(verdict, str):
        verdict = verdict.strip().lower()
    if verdict not in ('real', 'fake'):
        raise ValueError('Decision must be real or fake')
    reason = decision.get('reason')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Missing reason')
    return {'verdict': verdict, 'reason': reason.strip()}
