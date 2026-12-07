"""Task-neutral skills with a video-specific input and output contract."""

import json

from ..benchmark.prompts import _read_skill
from .data import model_input

CHECKS = ('Check_textual_factuality', 'Check_visual_manipulation',
          'Check_cross_modal_consistency')
TOOLS = ('inspect_clip', 'read_text', 'transcribe_audio', 'search')

BASELINE = '''Assess whether the supplied claim and video form real or misleading content.
Use the supplied media and observations. A fake decision can concern the pairing,
not only altered video pixels. Keep repeated statements separate from corroboration.
Cite only supplied references. If evidence is insufficient, state that limitation
and choose the best-supported binary decision. Do not invent tool results.
Keep the literal claim separate from topic coverage. A news title can state a fact
that is not repeated in the supplied excerpt. A studio shot, missing event footage,
or a transcript that omits a detail does not refute that detail. Administrative,
historical, or policy facts often need an external source rather than more frames.
You receive still frames, not a playable video or an audio stream. Describe speech
only when a transcript is supplied. Text that looks like subtitles remains visible
text; do not claim to have heard it or to have checked the complete audio.'''

DECISION = '''Return one JSON object, without a reasoning trace:
{"verdict":"real or fake", "evidence_sufficiency":"sufficient or insufficient",
 "reason":"short decisive reason", "uncertainty":"unresolved point or none",
 "findings":[{"claim":"literal assertion", "status":"supports, contradicts, insufficient, or uncertain",
 "channel":"visual, on_screen_text, speech, or external",
 "evidence_refs":["supplied reference"], "observation":"specific fact or visible detail"}]}
Use exact values from the alternatives. First assess support and contradiction;
then give the required binary prediction. A fake prediction requires a stated
contradiction to be evidence-based; a real prediction requires stated support.
When neither is established, report evidence_sufficiency as insufficient and keep
all unsupported findings insufficient or uncertain. The binary prediction is then
a forced choice, not a verified conclusion. Do not justify it by claiming that
missing footage, an omitted transcript detail, or an absent search result proves
falsehood. Do not automatically choose real or fake when evidence is missing.
If relevant material assertions are contradicted, explain the specific conflict;
do not substitute a related topic or a generic scene for the asserted event.
State when a binary decision remains uncertain. Do not output other task
categories. Every evidence reference must exist in the supplied input.'''


def instructions(condition, route=None):
    if condition not in ('baseline', 'unified', 'routed'):
        raise ValueError('Unknown condition')
    sections = [BASELINE]
    if condition != 'baseline':
        sections.append(_read_skill('unified'))
    if route is not None:
        sections.append('ROUTE (questions, not findings):\n' + json.dumps(route))
        sections.append('Answer the routed questions with the unified workflow. No separate '
                        'video specialists run in this version. Preserve unresolved questions.')
    return '\n\n'.join(sections + [DECISION])


def router_instructions(available_tools, max_tools):
    descriptions = {
        'inspect_clip': 'four still frames from a time interval; visual information only, NO audio',
        'read_text': 'visible text read from a supplied frame; NO audio or external verification',
        'transcribe_audio': 'speech text from raw audio; it does not verify whether speech is true',
        'search': 'external source snippets; it cannot inspect or hear the video',
    }
    tool_details = '\n'.join(f'- {name}: {descriptions[name]}' for name in available_tools)
    return _read_skill('router') + '\n\n' + f'''Return one JSON object only:
{{"visual_screen":"cue_found or no_clear_cue or uncertain", "visual_cue":"brief observation",
"selected_skills":["exact check identifier"],
"route_reasons":{{"selected identifier":"specific question"}},
"unresolved_questions":["specific unresolved question"],
"tool_requests":[{{"tool":"available tool", "question":"specific question",
"evidence_need":"visual_detail, visible_text, spoken_content, or external_fact",
"expected_observation":"what this tool could return to settle the question",
"query":"search text only for search", "start_seconds":0, "end_seconds":1,
"frame_index":0}}]}}
Available check identifiers: {', '.join(CHECKS)}.
The only executable tools in this request are: {', '.join(available_tools) or 'none'}.
{tool_details}
No other tool may appear in tool_requests. State a missing capability in
unresolved_questions rather than requesting an unavailable tool.
Match evidence_need exactly: inspect_clip uses visual_detail, read_text uses
visible_text, transcribe_audio uses spoken_content, and search uses external_fact.
More frames cannot establish an administrative action or an event's factual truth
without an observable cue. If search is unavailable, leave an external fact open;
do not replace search with a frame request. Select an interval only when a specific
additional visible observation could resolve a claim element, not to seek agreement.
Request at most {max_tools} tools,
at most one clip inspection, and at most one audio transcription. For inspect_clip,
provide start_seconds and end_seconds. For read_text, provide a zero-based frame_index.
For search, provide query. Omit fields that do not apply. Empty selected_skills is
valid with an unresolved question. Each selected check needs a specific question.
You receive no audio stream. Do not describe speech without a supplied transcript.
If transcription is unavailable, leave spoken-content questions unresolved. A visual
interval inspection cannot answer a spoken-content question.
Do not decide the final verdict or create findings. A sequence question uses the
unified workflow and an interval request; no new specialist is available.'''


def input_text(record, observations=None, route=None):
    supplied = model_input(record)
    # Image bytes and frame references are sent separately in ordered content parts.
    supplied['frames'] = [{k: f.get(k) for k in ('reference', 'time_seconds')}
                          for f in record['frames']]
    # Exclude raw API traces from the language input.
    for key in ('transcript', 'ocr'):
        if isinstance(supplied.get(key), dict):
            supplied[key] = {k: v for k, v in supplied[key].items() if k != 'api_response'}
    observations = [dict(o, frames=[{k: f.get(k) for k in ('reference', 'time_seconds')}
                                    for f in o['frames']]) if 'frames' in o else o
                    for o in observations or []]
    return json.dumps({'input': supplied, 'tool_observations': observations,
                       'route': route}, ensure_ascii=False)
