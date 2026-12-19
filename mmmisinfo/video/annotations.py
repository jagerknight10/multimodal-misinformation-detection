"""Partial supervision: None means unknown; verdicts never determine provenance."""

import math

MECHANISM_NAMES = ('textual', 'visual_forensic', 'cross_modal')
VISUAL_EVIDENCE_NAMES = ('visual_contradiction', 'visual_unsupported')


def probability(value):
    if value is None or value == '' or value == -1:
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ('unknown', 'unverified', 'none', 'null', 'nan'):
            return None
        if value in ('true', 'yes'):
            return 1.0
        if value in ('false', 'no'):
            return 0.0
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f'Expected a probability or unknown, got {value!r}')
    return result


def mechanism_supervision(record):
    targets = record.get('mechanism_targets')
    if targets is None:
        if record.get('expected_verdict') == 'real':
            targets = [0, 0, 0]  # Deception labels, not pixel provenance.
        elif str(record.get('dataset', '')).lower() == 'fakevv' or str(record.get('sample_id', '')).startswith('fakevv-'):
            targets = [None, 0, 1]  # Title pairing changed; standalone text truth is unknown.
        else:
            targets = [None, None, None]
    if not isinstance(targets, (list, tuple)) or len(targets) != 3:
        raise ValueError('mechanism_targets must contain three probabilities or nulls')
    targets = [probability(v) for v in targets]
    weights = record.get('mechanism_weights', [1.0] * 3)
    if len(weights) != 3:
        raise ValueError('mechanism_weights must contain three values')
    weights = [float(probability(w) or 0.0) if t is not None else 0.0 for t, w in zip(targets, weights)]
    return targets, weights


def visual_provenance(record):
    explicit = probability(record.get('visual_manipulation_target'))
    synthesis = probability(record.get('visual_synthesis'))
    editing = probability(record.get('visual_edit'))
    authentic = probability(record.get('authentic_pixels'))
    if explicit is None:
        if synthesis == 1 or editing == 1:
            explicit = 1.0
        elif synthesis == 0 and editing == 0:
            explicit = 0.0
        elif authentic is not None:
            explicit = 1.0 - authentic
    if authentic is not None and explicit is not None and abs(explicit - (1 - authentic)) > 1e-6:
        raise ValueError('Conflicting visual provenance annotations')
    return explicit


def visual_evidence_supervision(record):
    """Return two independent Yes/No visual-evidence targets: [contradicts_claim, claim_unsupported].

    Both labels are non-exclusive (both can be 1.0 on different parts of one claim, or both 0.0 when
    the video clearly supports the claim). Unknown values remain None so they produce zero loss.
    Real news clips default to contradicts=0.0 while leaving unsupported=None unless explicitly
    audited, because real reports frequently use generic B-roll.
    """
    raw = record.get('visual_evidence_targets')
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        targets = [probability(raw[0]), probability(raw[1])]
    else:
        contradicts = probability(record.get('visual_contradiction_target'))
        unsupported = probability(record.get('visual_unsupported_target'))
        if contradicts is None and record.get('expected_verdict') == 'real':
            contradicts = 0.0
        targets = [contradicts, unsupported]
    raw_weights = record.get('visual_evidence_weights', [1.0, 1.0])
    if not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != 2:
        raise ValueError('visual_evidence_weights must contain two values')
    weights = [float(probability(w) or 0.0) if t is not None else 0.0 for t, w in zip(targets, raw_weights)]
    return targets, weights
