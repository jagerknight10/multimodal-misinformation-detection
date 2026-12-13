"""Minimal native-video and transcript baseline, with resumable results."""

import argparse
import base64
import json
import time
from collections import Counter
from pathlib import Path

from .benchmark.runner import RateLimiter
from .benchmark.soclaas import SoCLaaSClient, load_env_file
from .video.data import digest, file_digest, read_rows, select_samples, write_json
from .video.routing import parse_decision
from .video.runner import successful, summarize

QUESTION = ('Does this video support the caption, or is the caption misleading in the context of the video?\n\n'
            'Caption: {caption}\nAudio transcript: {transcript}\n\n'
            'Respond with real or fake along with reasoning. Return a JSON object with '
            '"verdict" and "reason" fields.')


def run(records, output_dir, model='qwen3-vl:32b', rpm=2, max_tokens=1800,
        max_new_samples=None, client=None, dry_run=False):
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Input must contain unique sample IDs')
    if rpm <= 0 or max_tokens < 1 or (max_new_samples is not None and max_new_samples < 1):
        raise ValueError('RPM, output tokens, and sample limit must be positive')
    inputs, media_hashes = [], {}
    for row in records:
        if row.get('expected_verdict') not in ('real', 'fake'):
            raise ValueError('Dataset decision must be real or fake')
        video = row.get('video_path')
        if video and video not in media_hashes:
            media_hashes[video] = file_digest(video) if Path(video).is_file() else None
        inputs.append({'sample_id': row['sample_id'], 'source_video_id': row['source_video_id'],
                       'claim': row.get('claim'), 'transcript': (row.get('transcript') or {}).get('text'),
                       'video_path': video, 'expected_verdict': row['expected_verdict']})
    root = Path(output_dir)
    config_path, output = root / 'native_baseline_config.json', root / 'native_baseline.jsonl'
    code_paths = [Path(__file__), Path(__file__).parent / 'benchmark' / 'soclaas.py',
                  Path(__file__).parent / 'benchmark' / 'runner.py',
                  Path(__file__).parent / 'video' / 'runner.py', Path(__file__).parent / 'video' / 'routing.py',
                  Path(__file__).parent / 'video' / 'data.py']
    config = {'condition': 'native_baseline', 'model': model, 'inputs_hash': digest(inputs),
              'media_hashes': media_hashes, 'question': QUESTION, 'rpm': rpm,
              'temperature': 0, 'max_tokens': max_tokens,
              'implementation': {str(p.relative_to(Path(__file__).parent)): file_digest(p) for p in code_paths}}
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError('Run inputs, method, or settings changed; use another output directory')
    prior = read_rows(output) if output.is_file() else []
    if prior and not config_path.is_file():
        raise ValueError('Saved responses have no run configuration')
    ids = {r['sample_id'] for r in records}
    if any(r['sample_id'] not in ids for r in prior):
        raise ValueError('Saved responses contain unknown samples')
    latest = {row['sample_id']: row for row in prior}
    attempts = Counter(row['sample_id'] for row in prior)
    pending = [r for r in records if not successful(latest.get(r['sample_id'], {}))]
    if dry_run:
        return {'examples': len(records), 'pending': len(pending), 'condition': 'native_baseline',
                'model': model, 'model_calls_per_sample': 1,
                'missing_video_files': sum(media_hashes.get(r.get('video_path')) is None for r in records),
                'missing_transcripts': sum(not (r.get('transcript') or {}).get('text', '').strip() for r in records)}
    root.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    if not pending:
        result = summarize(records, prior)
        write_json(root / 'native_baseline_summary.json', result)
        return result
    load_env_file()
    client = client or SoCLaaSClient(model=model, max_retries=0, timeout=180)
    if client.model != model:
        raise ValueError('Client model differs from the run configuration')
    limiter = RateLimiter(rpm)
    for row in pending[:max_new_samples]:
        sample_id = row['sample_id']
        saved = {'sample_id': sample_id, 'source_video_id': row['source_video_id'],
                 'expected_verdict': row['expected_verdict'], 'condition': 'native_baseline',
                 'attempt': attempts[sample_id] + 1, 'model': model, 'decision': {}, 'error': None,
                 'video_path': row.get('video_path'), 'video_sha256': media_hashes.get(row.get('video_path'))}
        started = time.monotonic()
        try:
            caption = row.get('claim')
            transcript = (row.get('transcript') or {}).get('text')
            video = row.get('video_path')
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError('Missing caption')
            if not isinstance(transcript, str) or not transcript.strip():
                raise ValueError('Missing audio transcript')
            if not video or not media_hashes.get(video):
                raise FileNotFoundError(f'Video not found: {video}')
            prompt = QUESTION.format(caption=caption, transcript=transcript)
            saved['verifier_prompt'] = prompt
            encoded = base64.b64encode(Path(video).read_bytes()).decode('ascii')
            payload = {'model': model, 'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + encoded}}]}],
                'temperature': 0, 'max_tokens': max_tokens}
            limiter.acquire()
            reply = client._post('chat/completions', payload)
            saved['api_responses'] = {'verifier': reply}
            saved['raw_response'] = client.text_from_chat_response(reply)
            saved['decision'] = parse_decision(saved['raw_response'])
        except Exception as exc:
            saved['error'] = f'{type(exc).__name__}: {exc}'[:1500]
        saved['runtime_seconds'] = round(time.monotonic() - started, 3)
        with output.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(saved, ensure_ascii=False) + '\n')
        prior.append(saved)
        result = summarize(records, prior)
        write_json(root / 'native_baseline_summary.json', result)
        print(f"native_baseline: {result['completed']}/{len(records)} completed {sample_id} "
              f"attempt {saved['attempt']} {saved['decision'].get('verdict') or saved['error']}", flush=True)
    return summarize(records, prior)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sample-id', action='append')
    parser.add_argument('--model', default='qwen3-vl:32b')
    parser.add_argument('--rpm', type=float, default=2)
    parser.add_argument('--max-output-tokens', type=int, default=1800)
    parser.add_argument('--max-new-samples', type=int)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    records = select_samples(read_rows(args.manifest), args.sample_id)
    print(json.dumps(run(records, args.output_dir, args.model, args.rpm, args.max_output_tokens,
                         args.max_new_samples, dry_run=args.dry_run), indent=2))


if __name__ == '__main__':
    main()
