"""Partial supervision: None means unknown; verdicts never determine provenance."""

import math

MECHANISM_NAMES = ('textual', 'visual_forensic', 'cross_modal')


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
