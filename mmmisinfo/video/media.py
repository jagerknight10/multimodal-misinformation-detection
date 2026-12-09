"""Cached frame extraction and optional audio extraction. No model training."""

import json
import shutil
import subprocess
from pathlib import Path

from .data import digest, file_digest, write_json


def inspect_video(path):
    import cv2
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Video file is missing: {path}')
    size = path.stat().st_size
    if not size:
        raise ValueError(f'Video file is empty: {path}')
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or fps <= 0 or count <= 0:
            raise ValueError(f'Cannot read video: {path} ({size} bytes; OpenCV {cv2.__version__})')
        return {'fps': fps, 'frame_count': int(count), 'duration_seconds': count / fps}
    finally:
        capture.release()


def sample_frames(path, cache_root, count=8, start=0.0, end=None, prefix='frame'):
    import cv2
    if count < 1 or count > 64:
        raise ValueError('Frame count must be between 1 and 64')
    info = inspect_video(path)
    duration = info['duration_seconds']
    end = duration if end is None else end
    if not 0 <= start < end <= duration + 1e-6:
        raise ValueError('Requested interval is outside the video')
    spec = {'video_sha256': file_digest(path), 'count': count, 'start': start,
            'end': end, 'decoder': cv2.__version__, 'sampling': 'midpoint-v1'}
    root = Path(cache_root) / digest(spec)
    root.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        for index in range(count):
            requested = start + (end - start) * (index + 0.5) / count
            frame_number = min(info['frame_count'] - 1, int(requested * info['fps']))
            output = root / f'frame_{index+1:03d}.jpg'
            if not output.is_file():
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f'Cannot decode frame {frame_number} of {path}')
                temporary = output.with_name(output.stem + '.tmp.jpg')
                if not cv2.imwrite(str(temporary), frame):
                    raise ValueError('Cannot save frame')
                temporary.replace(output)
            frames.append({'path': str(output.resolve()), 'reference': f'{prefix}{index+1}',
                           'time_seconds': frame_number / info['fps']})
    finally:
        capture.release()
    return frames, info


def extract_audio(video_path, cache_root):
    executable = shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('Audio extraction requires ffmpeg on PATH')
    root = Path(cache_root) / file_digest(video_path)
    root.mkdir(parents=True, exist_ok=True)
    audio = root / 'audio.wav'
    if not audio.is_file():
        temporary = root / 'audio.tmp.wav'
        subprocess.run([executable, '-nostdin', '-v', 'error', '-y', '-i', str(video_path),
                        '-vn', '-ac', '1', '-ar', '16000', str(temporary)],
                       check=True, capture_output=True, timeout=120)
        temporary.replace(audio)
    return audio


def transcribe_video(video_path, cache_root, client, model):
    audio = extract_audio(video_path, cache_root)
    key = digest({'audio_sha256': file_digest(audio), 'model': model, 'format': 'verbose_json'})
    output = Path(cache_root) / (key + '.asr.json')
    if output.is_file():
        return json.loads(output.read_text())
    response = client.transcribe(audio, model=model)
    if not isinstance(response, dict) or not isinstance(response.get('text'), str):
        raise ValueError('ASR returned no transcript text')
    result = {'reference': 'audio1', 'text': response['text'],
              'segments': response.get('segments', []), 'model': model,
              'api_response': response}
    write_json(output, result)
    return result
