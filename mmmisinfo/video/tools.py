"""Small, bounded tools. All results retain their sources and raw responses."""

import json
import shutil
from pathlib import Path
from urllib.parse import urldefrag

from ..retrieval.pages import MAX_PAGES, MAX_PAGE_ATTEMPTS, cached_page, select_passages
from ..retrieval.serper import cached_search, load_serper_api_key
from .data import digest, file_digest, write_json
from .media import sample_frames, transcribe_video

OCR_INSTRUCTIONS = '''Read the supplied frames. Transcribe visible text without using any
claim or outside knowledge. Return a concise text report with exact frame references.
Mark unreadable text. Do not guess a name or word that cannot be read.'''


def read_text(client, frames, cache_root):
    key = digest({'model': client.model, 'prompt': OCR_INSTRUCTIONS,
                  'frames': [(f['reference'], file_digest(f['path'])) for f in frames]})
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (key + '.ocr.json')
    if path.is_file():
        return json.loads(path.read_text())
    reply = client.chat_media('Read the visible text in these frames.', frames,
                              OCR_INSTRUCTIONS, max_tokens=1600)
    text = client.text_from_chat_response(reply)
    if not text.strip():
        raise ValueError('Text reading returned no content')
    result = {'reference': 'ocr1', 'text': text, 'model': client.model,
              'api_response': reply}
    write_json(path, result)
    return result


def available_tools(record, allow_search=False, allow_asr=False, allow_ocr=False):
    tools = []
    if record.get('video_path') and Path(record['video_path']).is_file() and record.get('duration_seconds'):
        tools.append('inspect_clip')
        if allow_asr and not record.get('transcript') and shutil.which('ffmpeg'):
            tools.append('transcribe_audio')
    if allow_ocr and not record.get('ocr'):
        tools.append('read_text')
    if allow_search:
        tools.append('search')
    return tools


def search_evidence(query, cache_root, reference):
    result, path, hit = cached_search(query, 'search', Path(cache_root) / 'search', load_serper_api_key())
    sources, pages, seen = [], [], set()
    pages_read = 0
    for index, item in enumerate(result['response'].get('organic', [])[:MAX_PAGE_ATTEMPTS], 1):
        source = {'reference': f'{reference}-source{index}',
                  **{key: item.get(key, '') for key in ('title', 'link', 'snippet', 'date')},
                  'read_status': 'not_read'}
        sources.append(source)
        url = urldefrag(source['link'])[0] if source['link'] else ''
        if not url or url in seen or pages_read >= MAX_PAGES:
            continue
        seen.add(url)
        try:
            page, page_path, page_hit = cached_page(url, Path(cache_root) / 'pages')
            pages.append({'reference': source['reference'], 'cache_path': str(page_path),
                          'cache_hit': page_hit,
                          **{key: value for key, value in page.items() if key != 'text'}})
            source.update({key: page[key] for key in ('read_status', 'final_url', 'retrieved_at_utc',
                                                     'http_status', 'error', 'error_stage') if key in page})
            if page['read_status'] == 'read':
                source.update(page_title=page.get('title'), page_date=page.get('date'),
                              passages=[{'reference': f"{source['reference']}-p{i}", **passage}
                                        for i, passage in enumerate(select_passages(page['text'], query), 1)])
                pages_read += 1
        except Exception as exc:
            source.update(read_status='failed', error=f'{type(exc).__name__}: {exc}'[:700],
                          error_stage='page_read')
            pages.append({'reference': source['reference'], 'url': url,
                          'read_status': 'failed', 'error': source['error'], 'error_stage': 'page_read'})
    observation = {'reference': reference, 'tool': 'search',
                   'query': query, 'sources': sources,
                   'scope': 'Search snippets plus quoted passages from successfully read pages. '
                            'Failed or unread pages provide snippets only. No passage match is not a contradiction.'}
    return observation, {'cache_path': str(path), 'cache_hit': hit, 'result': result, 'pages': pages}


def execute_tools(route, record, client, cache_root, asr_model):
    observations, extra_frames, traces = [], [], []
    for index, request in enumerate(route['tool_requests'], 1):
        reference = f'tool{index}'
        name = request['tool']
        observation = {'reference': reference, 'tool': name, 'question': request.get('question', '')}
        try:
            if name == 'inspect_clip':
                frames, _ = sample_frames(record['video_path'], cache_root, count=4,
                                          start=request['start_seconds'], end=request['end_seconds'],
                                          prefix=reference + '-frame')
                extra_frames.extend(frames)
                observation['frames'] = frames
            elif name == 'transcribe_audio':
                result = transcribe_video(record['video_path'], cache_root, client, asr_model)
                observation.update({k: v for k, v in result.items() if k not in ('reference', 'api_response')})
                traces.append({'request': request, 'result': result})
            elif name == 'read_text':
                result = read_text(client, [record['frames'][request['frame_index']]], cache_root)
                observation['text'] = result['text']
                traces.append({'request': request, 'result': result})
            elif name == 'search':
                found, trace = search_evidence(request['query'], cache_root, reference)
                observation.update(found)
                traces.append({'request': request, **trace})
        except Exception as exc:
            observation['error'] = f'{type(exc).__name__}: {exc}'[:700]
            observation['scope'] = 'Tool failed; this result is not evidence.'
        observations.append(observation)
    return observations, extra_frames, traces
