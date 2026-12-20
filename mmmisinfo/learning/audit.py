"""Check experiment split boundaries before model loading."""

from collections import defaultdict
from pathlib import Path

from ..video.data import digest, file_digest
from ..video.annotations import visual_evidence_supervision, VISUAL_EVIDENCE_NAMES


def visual_label_coverage(splits):
    report = {}
    for split, records in splits.items():
        datasets = report.setdefault(split, {})
        for row in records:
            targets, weights = visual_evidence_supervision(row)
            group = datasets.setdefault(row.get('dataset', 'unknown'), {
                name: {'positive': 0, 'negative': 0, 'soft': 0, 'unknown_or_unweighted': 0} for name in VISUAL_EVIDENCE_NAMES})
            for name, target, weight in zip(VISUAL_EVIDENCE_NAMES, targets, weights):
                key = ('positive' if target == 1 else 'negative' if target == 0 else 'soft' if target is not None else 'unknown_or_unweighted') if weight > 0 else 'unknown_or_unweighted'
                group[name][key] += 1
    return report


def audit_splits(splits, allow_event_overlap=False):
    owners = defaultdict(lambda: defaultdict(set))
    file_hashes = {}
    for split, records in splits.items():
        if not records:
            raise ValueError(f'Empty {split} split')
        ids = set()
        for row in records:
            sid = row['sample_id']
            if sid in ids:
                raise ValueError(f'Duplicate sample ID in {split}: {sid}')
            ids.add(sid)
            declared = row.get('split')
            if declared == 'validation':
                declared = 'val'
            if declared and declared != split:
                raise ValueError(f'{sid} is declared {declared}, supplied as {split}')
            owners['sample'][sid].add(split)
            if row.get('source_video_id'):
                owners['source'][(row.get('dataset', ''), row['source_video_id'])].add(split)
                owners['related_video'][(row.get('dataset', ''), str(row['source_video_id']))].add(split)
            for related in row.get('related_video_ids') or []:
                owners['related_video'][(row.get('dataset', ''), str(related))].add(split)
            if row.get('event_group_id'):
                owners['event'][(row.get('dataset', ''), row['event_group_id'])].add(split)
            path = row.get('video_path')
            content_hash = row.get('video_sha256')
            if path and Path(path).is_file():
                path = str(Path(path).resolve())
                if path not in file_hashes:
                    file_hashes[path] = file_digest(path)
                if content_hash and content_hash != file_hashes[path]:
                    raise ValueError(f'Video content changed for {sid}')
                content_hash = file_hashes[path]
            if content_hash:
                owners['video_sha256'][content_hash].add(split)
            frame_paths = [str(Path(f['path']).resolve()) for f in row.get('frames', []) if f.get('path')]
            for frame in frame_paths:
                owners['frame_path'][frame].add(split)
            # Supplied audited perceptual fingerprints are candidates, not proof of duplication.
            if row.get('video_perceptual_hash'):
                owners['perceptual'][row['video_perceptual_hash']].add(split)
    overlaps = {kind: [str(key) for key, found in values.items() if len(found) > 1]
                for kind, values in owners.items()}
    for kind in ('sample', 'source', 'video_sha256', 'frame_path', 'related_video'):
        if overlaps.get(kind):
            raise ValueError(f'Cross-split {kind} overlap: {overlaps[kind][:5]}')
    if overlaps.get('event') and not allow_event_overlap:
        raise ValueError('Cross-split event overlap. Use official splits with an explicit event-overlap override, or supply event-disjoint splits.')
    return {'examples': {k: len(v) for k, v in splits.items()}, 'overlaps': overlaps,
            'visual_evidence_coverage': visual_label_coverage(splits),
            'hashed_video_files': len(file_hashes), 'allow_event_overlap': allow_event_overlap,
            'manifest_hashes': {k: digest(v) for k, v in splits.items()},
            'near_duplicate_candidates': near_duplicate_candidates(splits),
            'perceptual_coverage': {name: sum(bool(r.get('video_perceptual_hash')) for r in rows) for name, rows in splits.items()},
            'near_duplicate_detection': 'Approximate three-frame DCT candidates; inspect candidates and recrops separately.'}


def fingerprint_media(records):
    """Add exact hashes and three-frame DCT fingerprints for offline duplicate review."""
    import copy
    import cv2
    import numpy as np
    result, cache = [], {}
    for original in records:
        record = copy.deepcopy(original)
        path = record.get('video_path')
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f"Raw video required for fingerprinting: {record['sample_id']}")
        path = str(Path(path).resolve())
        if path not in cache:
            cap = cv2.VideoCapture(path)
            try:
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not cap.isOpened() or count < 1:
                    raise ValueError(f'Cannot decode video for fingerprinting: {path}')
                hashes = []
                for fraction in (.1, .5, .9):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, min(count-1, round((count-1)*fraction)))
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f'Cannot decode fingerprint frame: {path}')
                    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
                    coefficients = cv2.dct(gray)[:8, :8].flatten()
                    bits = coefficients > np.median(coefficients[1:])
                    hashes.append(f'{int("".join("1" if bit else "0" for bit in bits), 2):016x}')
                cache[path] = (file_digest(path), ''.join(hashes))
            finally:
                cap.release()
        record['video_sha256'], record['video_perceptual_hash'] = cache[path]
        record['perceptual_hash_method'] = 'three_frame_dct_v1'
        result.append(record)
    return result


def near_duplicate_candidates(splits, max_distance=12, max_candidates=100):
    """Approximate cross-split candidates, never automatic label changes or deletions."""
    bands = defaultdict(list)
    candidates, seen_pairs = [], set()
    for split, records in splits.items():
        for record in records:
            signature = record.get('video_perceptual_hash', '')
            if record.get('perceptual_hash_method') != 'three_frame_dct_v1' or len(signature) != 48:
                continue
            key = (split, record['sample_id'])
            prior = {}
            for band in range(6):
                for old in bands[(band, signature[band*8:band*8+8])]:
                    prior[old[0]] = old
            for other_key, other_signature in prior.values():
                pair = tuple(sorted((key, other_key)))
                if other_key[0] == split or pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                distance = (int(signature, 16)^int(other_signature, 16)).bit_count()
                if distance <= max_distance:
                    candidates.append({'first': other_key, 'second': key, 'hamming_distance': distance})
                    if len(candidates) >= max_candidates:
                        return candidates
            for band in range(6):
                bucket = bands[(band, signature[band*8:band*8+8])]
                bucket.append((key, signature))
                if len(bucket) > 1000:
                    del bucket[0]
    return candidates
