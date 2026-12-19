"""Prepare every example, checkpoint successes, and retain failures for repair."""

import copy
import errno
import json
from pathlib import Path

from ..benchmark.runner import RateLimiter
from ..benchmark.soclaas import SoCLaaSClient
from .client import PacedClient
from .data import audit, digest, file_digest, write_json, write_rows
from .media import inspect_video, sample_frames, transcribe_video
from .tools import OCR_INSTRUCTIONS, read_text


def prepare_records(records, output, cache_root='data/video/cache', sample_video=False,
                    frames=8, transcribe=False, ocr=False, model='qwen3-vl:32b',
                    asr_model='whisper-large-v3', rpm=2, client=None, sampling='midpoint-v1'):
    if rpm <= 0 or not 1 <= frames <= 64:
        raise ValueError('RPM must be positive and frames must be between 1 and 64')
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Preparation needs unique sample IDs')
    output = Path(output)
    checkpoint = output.parent / (output.stem + '_checkpoints')
    config = {'input_hash': digest(records), 'sample_video': sample_video, 'frames': frames,
              'transcribe': transcribe, 'ocr': ocr, 'model': model, 'asr_model': asr_model,
              'ocr_instructions': OCR_INSTRUCTIONS, 'sampling': sampling}
    config_path = checkpoint / 'config.json'
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError('Preparation inputs or settings changed; use another output path')
    checkpoint.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    hashes, ready, errors = {}, {}, []
    error_path = output.with_suffix('.prepare_errors.jsonl')
    client = client or (PacedClient(SoCLaaSClient(model=model, max_retries=0), RateLimiter(rpm))
                        if transcribe or ocr else None)
    for index, original in enumerate(records, 1):
        stage = 'input_media'
        try:
            paths = [original['video_path']] if original.get('video_path') else []
            if not sample_video:
                paths.extend(f['path'] for f in original['frames'])
            for path in paths:
                if path not in hashes:
                    hashes[path] = file_digest(path)
            media_hashes = {path: hashes[path] for path in paths}
            saved_path = checkpoint / (digest(original['sample_id']) + '.json')
            if saved_path.is_file():
                saved = json.loads(saved_path.read_text())
                if (saved['media_hashes'] == media_hashes and
                        all(Path(f['path']).is_file() for f in saved['record']['frames'])):
                    ready[original['sample_id']] = saved['record']
                    print(f"prepare: {index}/{len(records)} {original['sample_id']} cached", flush=True)
                    continue
            record = copy.deepcopy(original)
            video = record.get('video_path')
            stage = 'sample_video'
            if sample_video:
                if not video:
                    raise ValueError('Sampling requires video_path')
                record['frames'], info = sample_frames(video, cache_root, frames, sampling=sampling)
                record['frame_sampling'] = sampling
                record['video_sha256'] = media_hashes[video]
                record['source_fps'] = info['fps']
                record['duration_seconds'] = info['duration_seconds']
            elif video:
                record['duration_seconds'] = inspect_video(video)['duration_seconds']
            for frame in record['frames']:
                if not Path(frame['path']).is_file():
                    raise FileNotFoundError(frame['path'])
            if transcribe:
                stage = 'transcribe'
                if not video:
                    raise ValueError('Transcription requires video_path')
                record['transcript'] = transcribe_video(video, cache_root, client, asr_model)
            if ocr:
                stage = 'read_text'
                record['ocr'] = read_text(client, record['frames'], cache_root)
            stage = 'save'
            write_json(saved_path, {'media_hashes': media_hashes, 'record': record})
            ready[record['sample_id']] = record
            print(f"prepare: {index}/{len(records)} {record['sample_id']}", flush=True)
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                raise
            failure = {'sample_id': original['sample_id'], 'source_video_id': original['source_video_id'],
                       'video_path': original.get('video_path'), 'stage': stage,
                       'error': f'{type(exc).__name__}: {exc}'[:1500]}
            stderr = getattr(exc, 'stderr', None)
            if stderr:
                failure['stderr'] = (stderr.decode(errors='replace') if isinstance(stderr, bytes) else str(stderr))[:1500]
            errors.append(failure)
            write_rows(error_path, errors)
            print(f"prepare: {index}/{len(records)} {original['sample_id']} ERROR [{stage}]: {exc}", flush=True)
    complete = len(ready) == len(records)
    write_rows(error_path, errors)
    if complete:
        prepared = [ready[r['sample_id']] for r in records]
        write_rows(output, prepared)
    return {**(audit(prepared) if complete else {'examples': len(records)}),
            'completed': len(ready), 'pending': len(records) - len(ready), 'errors': len(errors),
            'complete': complete, 'output': str(output) if complete else None,
            'error_report': str(error_path), 'checkpoint_dir': str(checkpoint)}
