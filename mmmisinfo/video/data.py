"""Explicit conversion of released annotations into model inputs and references."""

import hashlib
import csv
import ast
import json
import random
import re
import copy
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .annotations import mechanism_supervision, visual_provenance


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def evidence_digest(record):
    """Bind supervision to supplied observations and the actual local media bytes."""
    paths = [f.get('path') for f in record.get('frames', [])] + [record.get('video_path')]
    return digest({'claim': record.get('claim'), 'duration': record.get('duration_seconds'),
                   'frozen': (record.get('frozen_search') or {}).get('observation'),
                   'evidence': record.get('evidence', []), 'ocr': record.get('ocr'),
                   'transcript': record.get('transcript'), 'frames': record.get('frames', []),
                   'media': {p: file_digest(p) for p in dict.fromkeys(paths) if p and Path(p).is_file()}})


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


def split_sources(records, first_size=1000, seed=42):
    """Make an exact-size, seeded partition without separating a source video."""
    if not 0 < first_size < len(records):
        raise ValueError('First size must be between 1 and the manifest size minus 1')
    if len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Repeated sample IDs')
    groups = Counter(r['source_video_id'] for r in records)
    sources = sorted(groups)
    random.Random(seed).shuffle(sources)
    # Whole groups can have different sizes. Keep a path to each reachable total
    # so exactly first_size examples are selected, rather than cutting a group.
    reachable = {0: None}
    for source in sources:
        for count in sorted(reachable, reverse=True):
            total = count + groups[source]
            if total <= first_size and total not in reachable:
                reachable[total] = (count, source)
        if first_size in reachable:
            break
    if first_size not in reachable:
        raise ValueError('Cannot make the requested size while keeping source videos together')
    selected, count = set(), first_size
    while count:
        count, source = reachable[count]
        selected.add(source)
    return ([r for r in records if r['source_video_id'] in selected],
            [r for r in records if r['source_video_id'] not in selected])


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


def _parse_publish_timestamp(value):
    """Normalize numeric ms/sec epoch or ISO-8601 date strings into UTC epoch seconds."""
    if value is None or value == '':
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric > 1e11:
            numeric /= 1000.0
        return numeric if numeric > 0 else None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r'\d+(\.\d+)?', text):
        return _parse_publish_timestamp(float(text))
    normalized = text.replace('Z', '+00:00')
    for fmt in (None, '%Y-%m-%d %H:%M:%S', '%Y-%m-%d', '%Y/%m/%d'):
        try:
            if fmt is None:
                dt = datetime.fromisoformat(normalized)
            else:
                dt = datetime.strptime(text, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def _read_json_or_jsonl(path):
    if Path(path).suffix.lower() == '.csv':
        # The official GroundLie360 scene/box annotations exceed csv's 128 KiB
        # field default. Bound a field by the local file size and restore the
        # process-wide setting after reading.
        previous_limit = csv.field_size_limit()
        try:
            csv.field_size_limit(max(previous_limit, Path(path).stat().st_size))
            with Path(path).open(encoding='utf-8-sig', newline='') as stream:
                return list(csv.DictReader(stream))
        finally:
            csv.field_size_limit(previous_limit)
    text = Path(path).read_text(encoding='utf-8').strip()
    if not text:
        return []
    if text[0] == '[':
        return json.loads(text)
    if text.startswith('{'):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        if obj is not None:
            if isinstance(obj.get('data'), list):
                return obj['data']
            return [obj]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _normalize_verdict(raw, skip_uncertain=False):
    if isinstance(raw, bool):
        return 'real' if raw else 'fake'
    if isinstance(raw, int) and raw in (0, 1):
        return 'fake' if raw == 1 else 'real'
    label = str(raw).strip().lower()
    if label in ('fake', 'false', 'misleading', 'manipulated', '1', 'yes'):
        return 'fake'
    if label in ('real', 'true', 'authentic', '0', 'no'):
        return 'real'
    if skip_uncertain and label in ('uncertain', 'unverified', 'nei', 'unknown'):
        return None
    raise ValueError(f'Unsupported veracity label: {raw!r}')


def load_fakett(annotations, video_root, split_file=None, frame_root=None, skip_uncertain=True):
    """Import FakeTT (ICTMCG/FakingRecipe) while keeping event and social metadata out of model_input."""
    raw_rows = _read_json_or_jsonl(annotations)
    allowed_ids = None
    if split_file is not None:
        allowed_ids = {line.strip() for line in Path(split_file).read_text(encoding='utf-8').splitlines()
                       if line.strip()}
    result = []
    for index, row in enumerate(raw_rows):
        video_id = str(row.get('video_id') or row.get('id') or '').strip()
        if not video_id or not re.fullmatch(r'[a-zA-Z0-9_.-]+', video_id):
            raise ValueError(f'Invalid FakeTT video_id at row {index}: {video_id!r}')
        if allowed_ids is not None and video_id not in allowed_ids:
            continue
        verdict = _normalize_verdict(row.get('annotation', row.get('label')), skip_uncertain=skip_uncertain)
        if verdict is None:
            continue
        description = str(row.get('description') or row.get('title') or '').strip()
        claim = description if description else '[No caption provided]'
        publish_ts = _parse_publish_timestamp(row.get('publish_time'))
        frames = []
        if frame_root is not None:
            candidate_dir = Path(inside(frame_root, video_id))
            if candidate_dir.is_dir():
                for i, img in enumerate(sorted(candidate_dir.glob('*.jpg')) + sorted(candidate_dir.glob('*.png'))):
                    frames.append({'path': str(img.resolve()), 'reference': f'frame{i+1}', 'time_seconds': None})
        video_file = video_id if video_id.endswith('.mp4') else f'{video_id}.mp4'
        result.append({
            'sample_id': f'fakett-{video_id}',
            'dataset': 'fakett',
            'source_video_id': video_id,
            'event_group_id': str(row.get('event') or '').strip() or None,
            'publish_timestamp': publish_ts,
            'claim': claim,
            'expected_verdict': verdict,
            'frames': frames,
            'video_path': inside(video_root, video_file) if video_root else None,
            'transcript': None,
            'ocr': None,
            'evidence': [],
        })
    return result


def temporal_split(records, ratios=(0.70, 0.15, 0.15)):
    """Chronological train/val/test split matching the 70/15/15 FakeTT/FakeSV protocol."""
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6 or any(r <= 0 for r in ratios):
        raise ValueError('Split ratios must be three positive numbers summing to 1.0')
    if any(r.get('publish_timestamp') is None for r in records):
        raise ValueError('Chronological splitting requires a publish timestamp for every row')
    ordered = sorted(records, key=lambda r: (r.get('publish_timestamp') is None,
                                             r.get('publish_timestamp') or 0.0,
                                             r['sample_id']))
    n = len(ordered)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    n_train = min(max(n_train, 1), max(n - 2, 1))
    n_val = min(max(n_val, 1), max(n - n_train - 1, 1))
    return {'train': ordered[:n_train],
            'val': ordered[n_train:n_train + n_val],
            'test': ordered[n_train + n_val:]}


def load_ravm(annotations, video_root, split=None, exclude_imported=True, deduplicate_manifests=None):
    """Import RAVM (VMD-FACT, CVPR 2026) with RAVM* cross-dataset deduplication and 3-way attribution."""
    raw_rows = _read_json_or_jsonl(annotations)
    banned_claims, banned_videos = set(), set()
    for manifest_path in deduplicate_manifests or ():
        for existing in read_rows(manifest_path):
            norm_claim = re.sub(r'\s+', ' ', existing.get('claim', '').strip().lower())
            if norm_claim:
                banned_claims.add(hashlib.sha256(norm_claim.encode('utf-8')).hexdigest())
            if existing.get('source_video_id'):
                banned_videos.add(str(existing['source_video_id']).strip())
    target_split = split.lower() if split else None
    if target_split == 'validation':
        target_split = 'val'
    result = []
    for index, row in enumerate(raw_rows):
        origin = str(row.get('source_dataset') or row.get('origin') or row.get('source') or '').strip().lower()
        if exclude_imported and any(tag in origin for tag in ('fakett', 'fmnv', 'fakesv')):
            continue
        row_split = str(row.get('split') or '').strip().lower()
        if row_split == 'validation':
            row_split = 'val'
        if target_split and not row_split:
            raise ValueError('Requested split has no official row membership; supply a split-annotated manifest')
        if target_split and row_split != target_split:
            continue
        sample_key = str(row.get('sample_id') or row.get('video_id') or row.get('id') or f'{index:05d}').strip()
        claim = str(row.get('claim') or row.get('manipulated_claim') or row.get('title') or '').strip()
        if not claim:
            raise ValueError(f'Missing RAVM claim at row {index}')
        claim_hash = hashlib.sha256(re.sub(r'\s+', ' ', claim.lower()).encode('utf-8')).hexdigest()
        if claim_hash in banned_claims or sample_key in banned_videos:
            continue
        verdict = _normalize_verdict(row.get('veracity', row.get('label', row.get('annotation'))))
        raw_attr = row.get('attribution', row.get('manipulation_sources', row.get('manipulated_modality', [])))
        if isinstance(raw_attr, str):
            attr_tokens = {t.strip().lower() for t in re.split(r'[,;/+| ]+', raw_attr) if t.strip()}
        elif isinstance(raw_attr, dict):
            attr_tokens = {k.strip().lower() for k, v in raw_attr.items() if v}
        else:
            attr_tokens = {str(t).strip().lower() for t in (raw_attr or []) if str(t).strip()}
        if verdict == 'real':
            mech = [0, 0, 0]
        elif attr_tokens & {'claim', 'text', 'textual', 'replacement', 'rewriting', 'generation', 'video', 'visual', 'regeneration', 'fabrication', 'cross_modal', 'cross-modal', 'inconsistent', 'mismatch', 'audio', 'speech'}:
            mech = [int(bool(attr_tokens & {'claim', 'text', 'textual', 'replacement', 'rewriting', 'generation'})),
                    int(bool(attr_tokens & {'video', 'visual', 'regeneration', 'fabrication'})),
                    int(bool(attr_tokens & {'cross_modal', 'cross-modal', 'inconsistent', 'mismatch'}))]
        else:
            mech = [None, None, None]
        # Manipulation-source labels describe deception, not whether all real rows use camera pixels.
        provenance_record = {k: row.get(k) for k in ('visual_manipulation_target', 'visual_synthesis', 'visual_edit', 'authentic_pixels')}
        if attr_tokens & {'video', 'visual', 'regeneration', 'fabrication'}:
            provenance_record['visual_manipulation_target'] = 1.0
        visual = visual_provenance(provenance_record)
        authentic_pixels = None if visual is None else visual == 0
        rel_video = str(row.get('video_path') or row.get('video') or (sample_key + '.mp4')).strip()
        result.append({
            'sample_id': f'ravm-{sample_key}' if not sample_key.startswith('ravm-') else sample_key,
            'dataset': 'ravm',
            'source_video_id': Path(rel_video).stem,
            'split': row_split or target_split,
            'claim': claim,
            'expected_verdict': verdict,
            'mechanism_targets': mech,
            'mechanism_weights': [float(v is not None) for v in mech],
            'mechanism_source': 'annotation',
            'visual_manipulation_target': visual,
            'audio_manipulation': bool(attr_tokens & {'audio', 'speech'}),
            'authentic_pixels': authentic_pixels,
            'publish_timestamp': _parse_publish_timestamp(row.get('publish_time')),
            'intent_polarity': row.get('polarity', row.get('intent_polarity')),
            'frames': [],
            'video_path': inside(video_root, rel_video) if video_root else None,
            'transcript': None,
            'ocr': None,
            'evidence': [],
        })
    return result


def load_groundlie360(annotations, video_root, split=None):
    """Import GroundLie360 with 6 fake-type mechanism targets and temporal edit/CGI grounding spans."""
    raw_rows = _read_json_or_jsonl(annotations)
    target_split = split.lower() if split else None
    result = []
    for index, row in enumerate(raw_rows):
        row_split = str(row.get('split') or '').strip().lower()
        if target_split and not row_split:
            raise ValueError('Requested split has no official row membership')
        if target_split and row_split != target_split:
            continue
        vid = str(row.get('video_id') or row.get('id') or f'{index:05d}').strip()
        claim = str(row.get('title') or row.get('claim') or row.get('description') or '[No caption provided]').strip()
        verdict = _normalize_verdict(row.get('veracity', row.get('label', row.get('annotation', row.get('first_level_annotation')))))
        raw_types = row.get('fake_types') or row.get('types') or row.get('second_level_annotation') or []
        if isinstance(raw_types, str):
            raw_types = ast.literal_eval(raw_types) if raw_types.startswith('[') else [raw_types]
        fake_types = {str(t).strip().lower().replace('-', '_').replace(' ', '_')
                      for t in raw_types}
        known_gl_types = {
            'false_title', 'false_speech', 'factual_distortion',
            'temporal_edit', 'temporal_manipulation', 'cgi', 'spatial_manipulation',
            'contradictory_content', 'unsupported_content',
        }
        has_known_types = bool(fake_types & known_gl_types)
        if verdict == 'real':
            mech = [0, 0, 0]
            vis_contradicts = 0.0
            # Real news clips may still use generic B-roll; do not assume visual support without audit.
            vis_unsupported = None
        elif has_known_types:
            mech = [int(bool(fake_types & {'false_title', 'false_speech', 'factual_distortion'})),
                    int(bool(fake_types & {'temporal_edit', 'temporal_manipulation', 'cgi', 'spatial_manipulation'})),
                    int(bool(fake_types & {'contradictory_content', 'unsupported_content'}))]
            # Keep contradictory and unsupported as two independent non-exclusive binary targets.
            vis_contradicts = float('contradictory_content' in fake_types)
            vis_unsupported = float('unsupported_content' in fake_types)
        else:
            mech = [None, None, None]
            vis_contradicts = None
            vis_unsupported = None
        visual = visual_provenance(row)
        if fake_types & {'temporal_edit', 'temporal_manipulation', 'cgi', 'spatial_manipulation'}:
            visual = 1.0
        authentic_pixels = None if visual is None else visual == 0
        disputed_spans = {
            key: row.get(key)
            for key in (
                'contradictory_content_span', 'contradictory_span',
                'unsupported_content_span', 'unsupported_span',
                'false_title_span', 'false_speech_span', 'third_level_annotation',
                'title_third_level_annotation',
            )
            if row.get(key) not in (None, '', [])
        }
        related = set()
        for key in ('debunking_videoid', 'original_videoid', 'evidence_videoid'):
            values = row.get(key) or []
            if isinstance(values, str):
                values = ast.literal_eval(values)
            if not isinstance(values, (list, tuple)):
                raise ValueError(f'{key} must be a list of related video IDs')
            related.update(str(value).strip() for value in values if value is not None and str(value).strip())
        spans = []
        raw_spans = row.get('temporal_spans') or row.get('temporal_grounding') or []
        if isinstance(raw_spans, str):
            raw_spans = ast.literal_eval(raw_spans)
        if row.get('temporal_units', 'seconds') != 'seconds' and raw_spans:
            raise ValueError('Convert frame annotations using source timing before supplying temporal_spans')
        for span in raw_spans:
            if isinstance(span, (list, tuple)) and len(span) == 2:
                start_s, end_s = float(span[0]), float(span[1])
                if end_s >= start_s >= 0.0:
                    spans.append([start_s, end_s])
        rel_video = str(row.get('video_path') or row.get('video') or f'{vid}.mp4').strip()
        result.append({
            'sample_id': f'groundlie360-{vid}' if not vid.startswith('groundlie360-') else vid,
            'dataset': 'groundlie360',
            'source_video_id': Path(rel_video).stem,
            'publish_timestamp': (_parse_publish_timestamp(str(row['video_date']).split('.')[0][:4]+'-'+str(row['video_date']).split('.')[0][4:6]+'-'+str(row['video_date']).split('.')[0][6:8])
                                  if row.get('video_date') and len(str(row['video_date']).split('.')[0]) == 8
                                  else _parse_publish_timestamp(row.get('publish_time', row.get('date')))),
            'split': row_split or None,
            'claim': claim,
            'expected_verdict': verdict,
            'mechanism_targets': mech,
            'visual_contradiction_target': vis_contradicts,
            'visual_unsupported_target': vis_unsupported,
            'visual_evidence_targets': [vis_contradicts, vis_unsupported],
            'visual_evidence_weights': [float(vis_contradicts is not None), float(vis_unsupported is not None)],
            'fake_types': sorted(fake_types),
            'disputed_text_spans': disputed_spans,
            'related_video_ids': sorted(related),
            'authentic_pixels': authentic_pixels,
            'visual_manipulation_target': visual,
            'mechanism_source': 'annotation',
            'temporal_spans': spans,
            'temporal_annotation_kind': ('visual_manipulation' if spans and mech[1] == 1 else None),
            'temporal_edit_locations': row.get('temporal_edit_location'),
            'scene_frame_ranges': row.get('video_scene_segmentation'),
            'frames': [],
            'video_path': inside(video_root, rel_video) if video_root else None,
            'transcript': ({'reference': 'audio1', 'text': str(row.get('transcript') or row.get('video_transcript')).strip(),
                            'segments': [], 'origin': 'dataset'} if row.get('transcript') or row.get('video_transcript') else None),
            'ocr': None,
            'evidence': [],
        })
    return result
