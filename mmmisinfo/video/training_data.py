"""Checked, verdict-only import of the released Fact-R1 GRPO training rows."""

import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .data import _parse_publish_timestamp, _read_json_or_jsonl, file_digest, inside, load_fakevv, read_rows


_TITLE = re.compile(r"The news title is (['\"])(.*?)\1,?\s*(?=the news audio is|is this multimodal content manipulated\?)", re.I | re.S)
_SPEECH = re.compile(r"the news audio is (['\"])(.*?)\1,?\s*is this multimodal content manipulated\?", re.I | re.S)


def _normalized_title(text):
    return ' '.join(text.split()).rstrip('.').casefold()


def load_fakevv_grpo_training(annotations, title_metadata, official_test_annotations, video_root,
                             max_videos=None, seed=42, exclude_manifests=()):
    """Keep complete pairs whose declared labels agree with the title-construction metadata.

    This consistency check does not independently fact-check either title. Conflicts
    exclude the whole source; labels are never flipped. Non-FakeVV auxiliary rows,
    generated captions, original-title hints and solution entity strings are not inputs.
    """
    if max_videos is not None and max_videos < 1:
        raise ValueError('max_videos must be positive')
    test = load_fakevv(official_test_annotations, video_root)
    official_test_ids = {row['source_video_id'] for row in test}
    excluded_ids = set(official_test_ids)
    for manifest in exclude_manifests:
        excluded_ids.update(str(row['source_video_id']) for row in read_rows(manifest) if row.get('source_video_id'))

    metadata_labels = defaultdict(lambda: defaultdict(set))
    timestamps = {}
    metadata_rows = _read_json_or_jsonl(title_metadata)
    for index, row in enumerate(metadata_rows):
        source = row.get('raw_id')
        if not isinstance(source, str) or not re.fullmatch(r'[0-9a-f]{32}', source):
            raise ValueError(f'Invalid FakeVV metadata source at row {index}')
        for field, label in (('title', 'real'), ('fake_title', 'fake')):
            title = row.get(field)
            if isinstance(title, str) and title.strip():
                metadata_labels[source][_normalized_title(title)].add(label)
        timestamps.setdefault(source, _parse_publish_timestamp(row.get('time')))
    metadata_count = len(metadata_rows)
    del metadata_rows

    tasks = Counter()
    pairs = defaultdict(list)
    rejected = defaultdict(set)
    conflicts = 0
    for index, row in enumerate(_read_json_or_jsonl(annotations)):
        task = row.get('task')
        tasks[str(task)] += 1
        if task != 'fakevv':
            continue
        images = row.get('image')
        if not isinstance(images, list) or not images or not all(isinstance(p, str) for p in images):
            raise ValueError(f'Invalid FakeVV GRPO images at row {index}')
        source = Path(images[0]).parent.name
        if not re.fullmatch(r'[0-9a-f]{32}', source) or any(Path(p).parent.name != source for p in images):
            raise ValueError(f'Inconsistent FakeVV source images at row {index}')
        problem = row.get('problem')
        match = _TITLE.search(problem) if isinstance(problem, str) else None
        solution = row.get('solution')
        first = solution.strip().splitlines()[0] if isinstance(solution, str) and solution.strip() else ''
        answer = re.fullmatch(r'(yes|no)\.?', first, re.I)
        if match is None or answer is None:
            raise ValueError(f'Invalid FakeVV GRPO question or label at row {index}')
        claim = match.group(2)
        label = 'fake' if answer.group(1).lower() == 'yes' else 'real'
        if metadata_labels.get(source, {}).get(_normalized_title(claim), set()) != {label}:
            rejected[source].add('label_or_metadata_conflict')
            conflicts += 1
        speech = _SPEECH.search(problem)
        if speech is None and 'the news audio is' in problem.lower():
            raise ValueError(f'Unparsed FakeVV speech at row {index}')
        pairs[source].append((claim, label, speech.group(2) if speech else None))
    for source, examples in pairs.items():
        if source in excluded_ids:
            rejected[source].add('held_out_source')
        if len(examples) != 2 or {row[1] for row in examples} != {'real', 'fake'}:
            rejected[source].add('incomplete_pair')
        if len({row[2] for row in examples}) != 1:
            rejected[source].add('inconsistent_transcript')
        if any(len(labels) != 1 for labels in metadata_labels.get(source, {}).values()):
            rejected[source].add('ambiguous_title_metadata')
    eligible = sorted(set(pairs) - set(rejected))
    available = len(eligible)
    if not available:
        raise ValueError('No checked FakeVV training pairs remain')
    if max_videos is not None:
        if max_videos > available:
            raise ValueError(f'Requested {max_videos} videos, but only {available} checked pairs are available')
        random.Random(seed).shuffle(eligible)
        eligible = sorted(eligible[:max_videos])
    records = []
    for source in eligible:
        for claim, verdict, speech in pairs[source]:
            records.append({
                'sample_id': f'fakevv-train-{source}-{verdict}', 'dataset': 'fakevv',
                'source_video_id': source, 'split': 'train',
                'publish_timestamp': timestamps.get(source), 'claim': claim, 'expected_verdict': verdict,
                'video_path': inside(video_root, source + '.mp4'), 'frames': [],
                'transcript': {'reference': 'audio1', 'text': speech, 'segments': [], 'origin': 'dataset'} if speech else None,
                'ocr': None, 'evidence': [], 'authentic_pixels': None,
                'mechanism_targets': [None]*3, 'mechanism_weights': [0.0]*3,
                'visual_evidence_targets': [None, None], 'visual_evidence_weights': [0.0, 0.0],
                'verdict_label_source': 'released_grpo_and_title_metadata_agree',
            })
    report = {
        'tasks_in_release': dict(tasks), 'candidate_fakevv_sources': len(pairs),
        'eligible_paired_sources': available, 'selected_sources': len(eligible), 'examples': len(records),
        'verdicts': dict(Counter(r['expected_verdict'] for r in records)),
        'label_conflict_rows': conflicts,
        'rejected_sources': {sid: sorted(reasons) for sid, reasons in sorted(rejected.items())},
        'metadata_rows': metadata_count, 'metadata_test_source_overlap': len(set(metadata_labels) & official_test_ids),
        'official_test_sources_excluded': len(official_test_ids), 'seed': seed,
        'annotation_sha256': file_digest(annotations), 'title_metadata_sha256': file_digest(title_metadata),
        'official_test_sha256': file_digest(official_test_annotations),
        'scope': 'Binary verdict consistency only; no independent visual support, forensics or rationale labels.',
    }
    return records, report
