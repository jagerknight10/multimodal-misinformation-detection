"""Separate verdicts, grounded explanations, and partial mechanism supervision."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from ..video.annotations import MECHANISM_NAMES, mechanism_supervision, probability, visual_provenance
from ..video.data import digest, evidence_digest, model_input, read_rows, write_json, write_rows
from ..video.runner import successful
from .leak_filter import filter_record_evidence


def evidence_fingerprint(record):
    return evidence_digest(record)


def calibrate_teacher_reliability(audit_rows, min_examples=5):
    """Estimate reliability from independent, training-only human correctness audits."""
    groups = defaultdict(list)
    seen = set()
    for row in audit_rows:
        if row.get('split') != 'train' or row.get('review_source') != 'human':
            raise ValueError('Calibration needs human-reviewed training examples only')
        key = (row['sample_id'], row['group'])
        if key in seen or not isinstance(row.get('correct'), bool):
            raise ValueError('Audit rows must be unique and have a boolean correct field')
        seen.add(key)
        groups[row['group']].append(row['correct'])
    return {'method': 'beta_1_1_training_audit', 'min_examples': min_examples,
            'groups': {k: {'examples': len(v), 'correct': sum(v),
                           'weight': (sum(v) + 1) / (len(v) + 2) if len(v) >= min_examples else 0.0}
                       for k, v in groups.items()}}


def _references(record):
    refs = {f.get('reference') for f in record.get('frames', [])}
    for key in ('ocr', 'transcript'):
        if isinstance(record.get(key), dict):
            refs.add(record[key].get('reference'))
    refs.update(e.get('reference') for e in record.get('evidence', []))
    observation = ((record.get('frozen_search') or {}).get('observation') or {})
    for source in observation.get('sources', []):
        refs.add(source.get('reference'))
        refs.update(p.get('reference') for p in source.get('passages', []))
    return refs - {None, ''}


def _weight(calibration, group):
    return float(probability((calibration or {}).get('groups', {}).get(group, {}).get('weight', 0.0)) or 0.0)


def _valid_refs(refs, record):
    return isinstance(refs, list) and bool(refs) and all(isinstance(r, str) for r in refs) and set(refs).issubset(_references(record))


def infer_record_mechanisms_and_authenticity(record, teacher_row=None):
    """Compatibility helper; a route is not a finding."""
    targets, _ = mechanism_supervision(record)
    provenance = visual_provenance(record)
    return targets, None if provenance is None else provenance == 0.0


def build_target_payload(record, mech, teacher_row=None):
    """Never invent a rationale when only a verdict is annotated."""
    payload = {'verdict': record['expected_verdict']}
    if all(v is not None for v in mech):
        payload['active_mechanisms'] = [MECHANISM_NAMES[i] for i, v in enumerate(mech) if v >= 0.5]
    if record.get('verified_explanation'):
        payload['findings'] = str(record['verified_explanation'])
    elif teacher_row is not None and float(record.get('explanation_weight', 0.0)) > 0:
        payload['findings'] = str(teacher_row['decision'].get('reason') or '').strip()
    if record.get('temporal_annotation_kind') in ('visual_manipulation', 'cross_modal_conflict') and record.get('temporal_spans'):
        payload['key_timestamps'] = record['temporal_spans'][0]
    return payload


def export_distillation_manifest(records: Iterable[dict], output_path: str | Path,
                                 teacher_jsonl=None, require_teacher_match=False,
                                 calibration=None, teacher_audit=None):
    records = list(records)
    latest = {}
    if teacher_jsonl is not None:
        if not Path(teacher_jsonl).is_file():
            raise FileNotFoundError(teacher_jsonl)
        latest = {r['sample_id']: r for r in read_rows(teacher_jsonl)}
    audits = {r['sample_id']: r for r in (teacher_audit or [])}
    exported = []
    counts = defaultdict(int)
    for original in records:
        if original.get('split') not in (None, '', 'train'):
            raise ValueError('Distillation export accepts training records only')
        record, _ = filter_record_evidence(original)
        teacher = latest.get(record['sample_id'])
        matched = teacher is not None and successful(teacher) and teacher['decision']['verdict'] == record['expected_verdict']
        counts['missing_teacher_traces' if teacher is None else
               'accepted_teacher_traces' if matched else 'rejected_teacher_traces'] += 1
        if require_teacher_match and not matched:
            continue
        if record.get('distill_target_text') and record.get('supervision_version') != 2:
            raise ValueError('Rebuild legacy distillation exports from the prepared source manifest')
        targets, weights = mechanism_supervision(record)
        sources = list(record.get('mechanism_label_sources', ['annotation' if t is not None else 'unknown' for t in targets]))
        record['mechanism_label_sources'] = sources
        record['mechanism_targets'], record['mechanism_weights'] = targets, weights
        record['mechanism_source'] = record.get('mechanism_source', 'annotation' if any(weights) else 'unknown')
        record['visual_manipulation_target'] = visual_provenance(record)
        record['authentic_pixels'] = (None if record['visual_manipulation_target'] is None
                                      else record['visual_manipulation_target'] == 0.0)
        record['explanation_weight'] = 1.0 if record.get('verified_explanation') else 0.0
        fingerprint = evidence_fingerprint(record)
        audit = audits.get(record['sample_id'], {})
        if audit and (audit.get('split') != 'train' or audit.get('review_source') != 'human'):
            raise ValueError('Teacher audits must be human-reviewed training examples')
        same_input = matched and teacher.get('evidence_hash') == fingerprint
        if (matched and audit.get('evidence_hash') == fingerprint
                and teacher.get('input_hash') == digest(model_input(record))):
            # A human can recheck a legacy reason against the current supplied inputs.
            same_input = True

        if same_input:
            decision = teacher['decision']
            refs = decision.get('evidence_refs', [])
            supported = _valid_refs(refs, record)
            if audit.get('evidence_hash') == fingerprint and audit.get('explanation_verified') is True:
                record['explanation_weight'] = 1.0
            elif supported:
                record['explanation_weight'] = _weight(calibration, decision.get('reliability_group', 'explanation'))
            findings = decision.get('mechanism_findings', [])
            for finding in findings if isinstance(findings, list) else []:
                if not isinstance(finding, dict):
                    continue
                if finding.get('mechanism') not in MECHANISM_NAMES:
                    continue
                i = MECHANISM_NAMES.index(finding['mechanism'])
                refs = finding.get('evidence_refs', [])
                reliability = _weight(calibration, finding.get('reliability_group', finding['mechanism']))
                if targets[i] is None and _valid_refs(refs, record) and reliability > 0:
                    try:
                        targets[i] = probability(finding.get('target'))
                    except (ValueError, TypeError):
                        continue
                    sources[i] = 'teacher_silver'
                    weights[i] = reliability if targets[i] is not None else 0.0
                    record['mechanism_source'] = 'teacher_silver'
            if audit.get('evidence_hash') == fingerprint and 'mechanism_targets' in audit:
                reviewed, reviewed_weights = mechanism_supervision(audit)
                for i, target in enumerate(reviewed):
                    if target is not None:
                        targets[i], weights[i] = target, reviewed_weights[i]
                        sources[i] = 'human'
                record['mechanism_source'] = 'human'
        if record['explanation_weight'] > 0 and same_input and teacher['decision'].get('reason'):
            counts['grounded_explanations'] += 1
        payload = build_target_payload(record, targets, teacher if same_input else None)
        record.update(distill_target=payload, distill_target_text=json.dumps(payload, ensure_ascii=False),
                      evidence_hash=fingerprint, supervision_version=2,
                      teacher_source='v2_routed_accepted' if same_input else 'verdict_or_annotation')
        exported.append(record)
    output_path = Path(output_path)
    write_rows(output_path, exported)
    summary = {'input_examples': len(records), 'exported_examples': len(exported),
               **{k: counts[k] for k in ('accepted_teacher_traces', 'rejected_teacher_traces',
                                        'missing_teacher_traces', 'grounded_explanations')},
               'require_teacher_match': require_teacher_match, 'output': str(output_path)}
    write_json(output_path.with_suffix('.distill_summary.json'), summary)
    return summary
