"""Explicit conversion of released annotations into model inputs and references."""

import hashlib
import json
import random
import re
import copy
from collections import Counter
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    temporary.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Media path escapes its root: {relative}')
    return str(path)


def load_fakevv(annotations, frame_root, video_root=None):
    """Never pass assistant messages, source headlines, or reference answers to a model."""
    records = json.loads(Path(annotations).read_text())
    result = []
    for index, row in enumerate(records):
        messages = row['messages']
        users = [m['content'] for m in messages if m['role'] == 'user']
        answers = [m['content'] for m in messages if m['role'] == 'assistant']
        if len(users) != 1 or len(answers) != 1:
            raise ValueError(f'Unexpected message structure at row {index}')
        match = re.search(
            r"The news title is (['\"])(.*?)\1,?\s*(?=the news audio is|is this multimodal content manipulated\?)",
            users[0], re.DOTALL | re.IGNORECASE)
        speech = re.search(
            r"the news audio is (['\"])(.*?)\1,?\s*is this multimodal content manipulated\?",
            users[0], re.DOTALL | re.IGNORECASE)
        answer = re.fullmatch(r'\s*<answer>\s*(yes|no)\s*\.?\s*</answer>\s*',
                              answers[0], re.IGNORECASE)
        if not match or not answer:
            raise ValueError(f'Unexpected FakeVV format at row {index}')
        images = row['images']
        source = Path(images[0]).parent.name
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', source):
            raise ValueError('Invalid source video identifier')
        if any(Path(image).parent.name != source for image in images):
            raise ValueError('Frames from different videos in one example')
        result.append({
            'sample_id': f'fakevv-{index:05d}', 'source_video_id': source,
            'claim': match.group(2),
            'expected_verdict': 'fake' if answer.group(1).lower() == 'yes' else 'real',
            'frames': [{'path': inside(frame_root, image), 'reference': f'frame{i+1}',
                        'time_seconds': None} for i, image in enumerate(images)],
            'video_path': inside(video_root, source + '.mp4') if video_root else None,
            'transcript': ({'reference': 'audio1', 'text': speech.group(2),
                            'segments': [], 'origin': 'dataset'} if speech else None),
            'ocr': None, 'evidence': [],
        })
    return result


def select_sources(records, max_videos=None, seed=20261125):
    sources = sorted({row['source_video_id'] for row in records})
    if max_videos is not None:
        if max_videos < 1:
            raise ValueError('max-videos must be positive')
        random.Random(seed).shuffle(sources)
        sources = sources[:max_videos]
    selected = set(sources)
    return [row for row in records if row['source_video_id'] in selected]


def audit(records):
    counts = Counter(row['source_video_id'] for row in records)
    return {'examples': len(records), 'source_videos': len(counts),
            'expected_decisions': dict(Counter(row['expected_verdict'] for row in records)),
            'examples_per_source': dict(Counter(counts.values())),
            'missing_frames': sum(not Path(f['path']).is_file()
                                  for row in records for f in row['frames']),
            'available_videos': len({row['source_video_id'] for row in records
                                    if row.get('video_path') and Path(row['video_path']).is_file()})}


def model_input(record):
    """Whitelist public observations. Reference decisions and arbitrary metadata stay out."""
    return {key: record.get(key) for key in ('claim', 'frames', 'duration_seconds',
                                           'transcript', 'ocr', 'evidence')}


def repair_inputs(records, annotations):
    """Repair claim parsing while retaining the exact prepared media and observations."""
    released = {row['sample_id']: row for row in load_fakevv(annotations, Path(annotations).parent)}
    repaired = copy.deepcopy(records)
    for row in repaired:
        original = released.get(row['sample_id'])
        if (not original or original['source_video_id'] != row['source_video_id']
                or original['expected_verdict'] != row['expected_verdict']):
            raise ValueError('Annotations do not match the existing diagnostic samples')
        row['claim'] = original['claim']
        if not row.get('transcript'):
            row['transcript'] = original['transcript']
    return repaired


def select_samples(records, sample_ids):
    if not sample_ids:
        return records
    by_id = {row['sample_id']: row for row in records}
    if len(sample_ids) != len(set(sample_ids)) or any(s not in by_id for s in sample_ids):
        raise ValueError('Sample IDs must be unique and present in the manifest')
    return [by_id[sample_id] for sample_id in sample_ids]
