"""Resumable DSVA evaluation with explicit failures and independently labelled metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from ..video.annotations import MECHANISM_NAMES, VISUAL_EVIDENCE_NAMES
from ..video.data import digest, file_digest, read_rows, write_json, write_rows
from .banner_detector import BannerClassifier
from .dataset import DSVAVideoDataset
from .dsva_adapter import DSVAConfig
from .dsva_qwen_vl import Qwen25VLWithDSVA
from .train_dsva import _build_collator_for_model


def _prf1(tp, fp, fn):
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    return {'precision': precision, 'recall': recall,
            'f1': 2*precision*recall/(precision+recall) if precision+recall else 0.0}


def _merge_intervals(spans, duration=None):
    valid = []
    for span in spans:
        if len(span) != 2:
            raise ValueError('Intervals must have two endpoints')
        start, end = map(float, span)
        if duration is not None:
            start, end = max(0.0, start), min(duration, end)
        if end > start:
            valid.append([start, end])
    merged = []
    for start, end in sorted(valid):
        if merged and start <= merged[-1][1]+1e-8:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _extract_contiguous_intervals(tubelet_probs, duration_seconds, threshold=.5, tubelet_intervals=None):
    if tubelet_intervals is None:
        return []  # Unknown timing is not reconstructed from uniform bins.
    if len(tubelet_probs) != len(tubelet_intervals):
        raise ValueError('Timing windows differ from model tubelets')
    return _merge_intervals([span for prob, span in zip(tubelet_probs, tubelet_intervals) if prob >= threshold], duration_seconds)


def compute_intervals_iou(pred_spans, gold_spans, duration_seconds, grid_points=None):
    """Exact interval union IoU, a diagnostic distinct from official scene-transition F1."""
    pred = _merge_intervals(pred_spans, duration_seconds)
    gold = _merge_intervals(gold_spans, duration_seconds)
    intersection = sum(max(0., min(b, d)-max(a, c)) for a, b in pred for c, d in gold)
    union = sum(b-a for a, b in pred+gold)-intersection
    return intersection/union if union else 0.0


def compute_evaluation_metrics(rows):
    if not rows:
        return {'examples': 0}
    per_class = {}
    for label in ('fake', 'real'):
        tp = sum(r['expected_verdict'] == label and r['decision'].get('verdict') == label for r in rows)
        fp = sum(r['expected_verdict'] != label and r['decision'].get('verdict') == label for r in rows)
        fn = sum(r['expected_verdict'] == label and r['decision'].get('verdict') != label for r in rows)
        per_class[label] = _prf1(tp, fp, fn)
    valid = [r for r in rows if r['decision'].get('verdict') in ('fake', 'real') and not r.get('error')]
    correct = sum(r['decision'].get('verdict') == r['expected_verdict'] for r in valid)
    attribution = {}
    exact = evaluated = 0
    for i, name in enumerate(MECHANISM_NAMES):
        labelled = []
        for row in rows:
            target = row.get('gold_mechanisms', [None]*3)[i]
            weights = row.get('mechanism_weights', [1]*3)
            if target in (0, 1) and weights[i] == 1 and row.get('mechanism_label_sources', [row.get('mechanism_source', 'annotation')]*3)[i] != 'teacher_silver':
                p = (row.get('attribution_probs') or {}).get(name)
                labelled.append((target, int(p >= .5) if p is not None else None))
        attribution[name] = {**_prf1(sum(g == p == 1 for g, p in labelled),
                                    sum(g == 0 and p == 1 for g, p in labelled),
                                    sum(g == 1 and p != 1 for g, p in labelled)),
                             'known_labels': len(labelled)}
    for row in rows:
        gold = row.get('gold_mechanisms', [])
        weights = row.get('mechanism_weights', [])
        if len(gold) == 3 and all(g in (0, 1) for g in gold) and weights == [1, 1, 1] and all(x != 'teacher_silver' for x in row.get('mechanism_label_sources', [row.get('mechanism_source')]*3)):
            evaluated += 1
            probs = row.get('attribution_probs') or {}
            exact += int(all(name in probs and int(probs[name] >= .5) == gold[i] for i, name in enumerate(MECHANISM_NAMES)))
    authentic = [r for r in rows if r.get('visual_target') == 0 or r.get('authentic_pixels') is True]
    authentic_scored = [r for r in authentic if r.get('forensic_tubelet_probs')]
    tubelets = [p for r in authentic_scored for p in r['forensic_tubelet_probs']]
    temporal = []
    for row in rows:
        if row.get('gold_temporal_spans') and row.get('tubelet_intervals'):
            kind = row.get('temporal_annotation_kind')
            predicted = row.get('predicted_forensic_spans', []) if kind == 'visual_manipulation' else row.get('predicted_context_spans', [])
            if kind in ('visual_manipulation', 'cross_modal_conflict'):
                temporal.append(compute_intervals_iou(predicted, row['gold_temporal_spans'], row['duration_seconds']))
    labelled_heads = [v['f1'] for v in attribution.values() if v['known_labels']]
    visual_evidence = {}
    for i, name in enumerate(VISUAL_EVIDENCE_NAMES):
        vis_labelled = []
        for row in rows:
            target = (row.get('gold_visual_evidence') or [None, None])[i]
            weights = row.get('visual_evidence_weights', [1.0, 1.0])
            if target in (0, 1) and weights[i] == 1:
                p = (row.get('visual_evidence_probs') or {}).get(name)
                vis_labelled.append((target, int(p >= 0.5) if p is not None else None))
        visual_evidence[name] = {
            **_prf1(
                sum(g == p == 1 for g, p in vis_labelled),
                sum(g == 0 and p == 1 for g, p in vis_labelled),
                sum(g == 1 and p != 1 for g, p in vis_labelled),
            ),
            'known_labels': len(vis_labelled),
        }
    vis_labelled_f1s = [v['f1'] for v in visual_evidence.values() if v['known_labels']]
    summary = {'examples': len(rows), 'valid_decisions': len(valid), 'invalid_or_failed': len(rows)-len(valid),
               'coverage': len(valid)/len(rows), 'accuracy': correct/len(rows),
               'valid_decision_accuracy': correct/len(valid) if valid else None,
               'macro_f1': sum(v['f1'] for v in per_class.values())/2, **per_class,
               'json_parse_rate': sum(bool(r['decision'].get('parsed_ok')) for r in rows)/len(rows),
               'attribution': {'evaluated_examples': evaluated, 'subset_exact_match': exact/evaluated if evaluated else None,
                               'macro_f1': sum(labelled_heads)/len(labelled_heads) if labelled_heads else None,
                               'per_mechanism': attribution},
               'visual_evidence': {
                   'macro_f1': sum(vis_labelled_f1s)/len(vis_labelled_f1s) if vis_labelled_f1s else None,
                   'per_head': visual_evidence,
               },
               'authentic_pixel_invariance': {'authentic_clips': len(authentic), 'scored_clips': len(authentic_scored),
                   'clip_forensic_fpr': sum(any(p >= .5 for p in r['forensic_tubelet_probs']) for r in authentic_scored)/len(authentic_scored) if authentic_scored else None,
                   'tubelet_forensic_fpr': sum(p >= .5 for p in tubelets)/len(tubelets) if tubelets else None}}
    if temporal:
        summary['temporal_grounding'] = {'annotated_clips': len(temporal),
            'sampled_window_union_iou': sum(temporal)/len(temporal),
            'IoU@0.3': sum(x >= .3 for x in temporal)/len(temporal),
            'IoU@0.5': sum(x >= .5 for x in temporal)/len(temporal),
            'protocol': 'Diagnostic exact interval union IoU over observed windows; not official GroundLie360 or POVFNDB metrics.'}
    pairs = {}
    for row in rows:
        if row.get('evaluation_pair_id') and row.get('evaluation_condition'):
            pairs.setdefault(row['evaluation_pair_id'], {})[row['evaluation_condition']] = row
    complete = [g for g in pairs.values() if all(c in g for c in ('clean', 'neutral', 'banner'))]
    if complete:
        def right(row):
            return not row.get('error') and row['decision'].get('verdict') == row['expected_verdict']
        neutral_correct = [g for g in complete if right(g['neutral'])]
        summary['banner_pairs'] = {
            'complete_source_groups': len(complete), 'incomplete_source_groups': len(pairs)-len(complete),
            'accuracy': {c: sum(right(g[c]) for g in complete)/len(complete) for c in ('clean', 'neutral', 'banner')},
            'neutral_correct_groups': len(neutral_correct),
            'neutral_to_banner_error_rate': (sum(not right(g['banner']) for g in neutral_correct)/len(neutral_correct)
                                             if neutral_correct else None),
            'all_conditions_correct': sum(all(right(r) for r in g.values()) for g in complete)/len(complete),
        }
    return summary


def _model_fingerprint(model):
    hasher = hashlib.sha256()
    hasher.update(str(model.base_model.config).encode())
    hasher.update(str(getattr(model.base_model.config, '_commit_hash', '')).encode())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            hasher.update(name.encode())
            hasher.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


@torch.no_grad()
def evaluate_dsva_loop(model, tokenizer, eval_dataset, output_jsonl, batch_size=1,
                       max_text_tokens=768, max_new_tokens=160, num_workers=0):
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError('batch_size and max_new_tokens must be positive')
    collator = _build_collator_for_model(model, tokenizer, max_text_tokens, False)
    tok = getattr(tokenizer, 'tokenizer', tokenizer)
    path = Path(output_jsonl)
    config_path = path.with_suffix('.eval_config.json')
    media = {}
    for record in eval_dataset.records:
        for source in [record.get('video_path')] + [f.get('path') for f in record.get('frames', [])]:
            if source and Path(source).is_file() and source not in media:
                media[source] = file_digest(source)
    from .train_dsva import prepare_temporal_batch, preprocessing_identity
    config = {'schema_version': 2, 'model': _model_fingerprint(model), 'manifest': digest(eval_dataset.records),
              'preprocessing_files': preprocessing_identity(eval_dataset),
              'media': media, 'num_frames': eval_dataset.num_frames, 'image_size': list(eval_dataset.target_hw),
              'dsva': model.dsva_config.to_dict(), 'max_text_tokens': max_text_tokens, 'max_new_tokens': max_new_tokens}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Evaluation method or inputs changed; use another output path')
    if path.exists() and not config_path.exists():
        raise ValueError('Existing predictions have no evaluation configuration')
    write_json(config_path, config)
    latest = {r['sample_id']: r for r in read_rows(path)} if path.exists() else {}
    ids = {r['sample_id'] for r in eval_dataset.records}
    if not set(latest).issubset(ids):
        raise ValueError('Evaluation output has unknown sample IDs')
    def failed(record, error):
        return {'sample_id': record['sample_id'], 'expected_verdict': record['expected_verdict'],
                'evaluation_pair_id': record.get('evaluation_pair_id'),
                'evaluation_condition': record.get('evaluation_condition'),
                'decision': {'verdict': None, 'parsed_ok': False}, 'error': str(error)}
    pending = [i for i, r in enumerate(eval_dataset.records) if r['sample_id'] not in latest
               or latest[r['sample_id']]['decision'].get('verdict') not in ('real', 'fake')]
    for start in range(0, len(pending), batch_size):
        items = []
        for index in pending[start:start+batch_size]:
            record = eval_dataset.records[index]
            try:
                items.append(eval_dataset[index])
            except Exception as error:
                latest[record['sample_id']] = failed(record, error)
        if items:
            batch = collator(items)
            try:
                batch = prepare_temporal_batch(model, tokenizer, batch, eval_dataset, max_text_tokens, False)
                items = batch.pop('_prepared_items', items)
                generations = model.generate_structured(batch, tokenizer=tok, max_new_tokens=max_new_tokens)
            except Exception as error:
                generations = [None]*len(items)
                for item in items:
                    latest[item['sample_id']] = failed(item, error)
            for item, gen in zip(items, generations):
                if gen is None:
                    continue
                ts = gen['key_timestamps']
                if ts and (item['tubelet_intervals'] is None or ts[-1] > item['duration_seconds']):
                    gen.update(verdict=None, parsed_ok=False, parse_error='unsupported_timestamps')
                latest[item['sample_id']] = {
                    'sample_id': item['sample_id'], 'source_video_id': item.get('source_video_id'),
                    'evaluation_pair_id': item.get('evaluation_pair_id'),
                    'evaluation_condition': item.get('evaluation_condition'),
                    'dataset': item['dataset'], 'expected_verdict': item['expected_verdict'],
                    'decision': {k: gen[k] for k in ('verdict', 'active_mechanisms', 'key_timestamps', 'findings', 'parsed_ok', 'parse_error')},
                    'attribution_probs': gen['attribution_probs'], 'gold_mechanisms': item['mechanism_targets'] if model.dsva_config.enabled else [None]*3,
                    'visual_evidence_probs': gen.get('visual_evidence_probs', {}),
                    'gold_visual_evidence': item.get('visual_evidence_targets', [-1.0, -1.0]) if model.dsva_config.enabled else [None, None],
                    'visual_evidence_weights': item.get('visual_evidence_weights', [0.0, 0.0]),
                    'selector_null_prob': gen.get('selector_null_prob'),
                    'selected_scan_indices': gen.get('selected_scan_indices', []),
                    'selected_source_indices': item.get('selected_source_indices', []),
                    'mechanism_weights': item['mechanism_weights'], 'mechanism_source': item['mechanism_source'],
                    'mechanism_label_sources': item['mechanism_label_sources'],
                    'visual_target': item['visual_target'], 'authentic_pixels': item['authentic_pixels'],
                    'forensic_tubelet_probs': gen['forensic_tubelet_probs'], 'context_tubelet_probs': gen['context_tubelet_probs'],
                    'context_attention_mass': gen['context_attention_mass'],
                    'predicted_forensic_spans': _extract_contiguous_intervals(gen['forensic_tubelet_probs'], item['duration_seconds'], tubelet_intervals=item['tubelet_intervals']),
                    'predicted_context_spans': _extract_contiguous_intervals(gen['context_tubelet_probs'], item['duration_seconds'], tubelet_intervals=item['tubelet_intervals']),
                    'gold_temporal_spans': item['temporal_spans'], 'temporal_annotation_kind': item['temporal_annotation_kind'],
                    'tubelet_intervals': item['tubelet_intervals'], 'duration_seconds': item['duration_seconds'],
                    'raw_generation': gen['raw_generation'], 'error': gen['parse_error']}
        write_rows(path, [latest[r['sample_id']] for r in eval_dataset.records if r['sample_id'] in latest])
    rows = [latest[r['sample_id']] for r in eval_dataset.records]
    summary = compute_evaluation_metrics(rows)
    write_json(path.with_suffix('.summary.json'), summary)
    return summary


def run_evaluation_from_checkpoint(manifest_path, checkpoint_dir, output_jsonl,
        model_name_or_path=None, num_frames=None, image_size=None, batch_size=1,
        max_text_tokens=None, max_new_tokens=160, precision='bf16', banner_classifier_path=None):
    checkpoint = Path(checkpoint_dir)
    meta = json.loads((checkpoint/'dsva_config.json').read_text())
    if meta.get('schema_version') != 2:
        raise ValueError('Legacy checkpoints need a schema migration; do not mix supervision versions')
    preprocessing = meta.get('preprocessing', {})
    model_name = model_name_or_path or meta.get('base_model')
    if not model_name:
        raise ValueError('A base model is required')
    for name, supplied in [('num_frames', num_frames), ('image_size', image_size), ('max_text_tokens', max_text_tokens)]:
        if supplied is not None and name in preprocessing and supplied != preprocessing[name]:
            raise ValueError(f'{name} differs from the training checkpoint')
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[precision] if torch.cuda.is_available() else torch.float32
    model, processor = Qwen25VLWithDSVA.from_pretrained(model_name,
        dsva_config=DSVAConfig(**meta['dsva_config']), torch_dtype=dtype, revision=meta.get('base_model_revision'),
        device_map={'': 'cuda:0'} if torch.cuda.is_available() else None,
        lora_rank=meta['lora_rank'], lora_alpha=meta['lora_alpha'], lora_dropout=meta['lora_dropout'],
        lora_targets=tuple(meta['lora_targets']))
    model.load_adapter(checkpoint)
    banner_clf = BannerClassifier.load(banner_classifier_path) if banner_classifier_path else None
    if preprocessing.get('banner_clf_sha256') != getattr(banner_clf, 'checkpoint_sha256', None):
        raise ValueError('Supply the banner classifier used by this checkpoint')
    vision = model.base_model.config.vision_config
    size = image_size or preprocessing.get('image_size', 224)
    dataset = DSVAVideoDataset(manifest_path, num_frames=num_frames or preprocessing.get('num_frames', 16),
        target_hw=(size, size), patch_size=vision.patch_size,
        temporal_patch_size=vision.temporal_patch_size, merge_size=vision.spatial_merge_size,
        banner_classifier=banner_clf,
        use_temporal_selector=model.dsva_config.use_temporal_selector and model.dsva_config.enabled)
    return evaluate_dsva_loop(model, processor, dataset, output_jsonl, batch_size,
                              max_text_tokens or preprocessing.get('max_text_tokens', 768), max_new_tokens)
