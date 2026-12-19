"""Regressions for supervision, visual information paths, timing, and experiment integrity."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from ..video.annotations import mechanism_supervision, visual_provenance
from ..video.data import load_ravm, load_groundlie360, model_input, digest, read_rows, write_rows
from .audit import audit_splits
from .dataset import DSVAVideoDataset, sample_record_video
from .dsva_adapter import DSVAConfig, DSVAOutputs, masked_binary_cross_entropy, compute_temporal_localization_loss
from .dsva_qwen_vl import Qwen25VLWithDSVA, parse_structured_prediction, register_dsva_special_tokens
from .eval_dsva import compute_evaluation_metrics, compute_intervals_iou, _extract_contiguous_intervals
from .leak_filter import filter_record_evidence
from .teacher_distill import export_distillation_manifest, calibrate_teacher_reliability, evidence_fingerprint
from .test_learning import build_tiny_qwen25vl
from .train_dsva import DSVATrainConfig, train_dsva_loop, _build_collator_for_model, _forward_batch


def make_frames(root, shade=90, overlay=None):
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for i in range(4):
        array = np.full((56, 56, 3), shade+i, dtype=np.uint8)
        if overlay is not None:
            array[:28] = overlay
        path = root/f'{i}.png'
        Image.fromarray(array).save(path)
        entries.append({'reference': f'frame{i+1}', 'path': str(path), 'time_seconds': float(i)})
    return entries


def make_record(root, sid='one', verdict='fake', shade=90, **extra):
    return {'sample_id': sid, 'source_video_id': sid, 'dataset': 'fakett',
            'claim': 'A test claim', 'expected_verdict': verdict,
            'frames': make_frames(root/sid, shade), 'duration_seconds': 4., **extra}


def tiny_model(context='pixel-mask', native=True):
    base, tok = build_tiny_qwen25vl()
    f, c = register_dsva_special_tokens(tok, base)
    model = Qwen25VLWithDSVA(base, DSVAConfig(adapter_dim=32, num_layers=1,
        num_heads=4, num_forensic_queries=4, num_context_queries=4,
        dropout=0, context_encoding=context, include_native_video_tokens=native),
        f, c, lora_rank=4, lora_alpha=8, lora_dropout=0)
    return model, tok


def temporal_output():
    return DSVAOutputs(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(2), torch.zeros(2),
                       torch.zeros(2, requires_grad=True), torch.zeros(2, requires_grad=True), torch.ones(2)/2)


def test_truth_is_not_provenance_and_unknowns_are_partial():
    assert visual_provenance({'expected_verdict': 'real'}) is None
    assert visual_provenance({'expected_verdict': 'real', 'visual_synthesis': True}) == 1
    assert mechanism_supervision({'expected_verdict': 'fake', 'route': {'selected_skills': ['Check_visual_manipulation']}}) == ([None]*3, [0]*3)
    with pytest.raises(ValueError):
        visual_provenance({'visual_synthesis': True, 'authentic_pixels': True})


def test_soft_label_weight_reduces_gradient_and_unknown_has_none():
    logits = torch.zeros(3, requires_grad=True)
    loss = masked_binary_cross_entropy(logits, torch.tensor([.8, .8, -1]), torch.tensor([1., .25, 0.]))
    loss.backward()
    assert logits.grad[2] == 0
    assert logits.grad[1] == pytest.approx(float(logits.grad[0])*.25)


def test_temporal_loss_never_uses_false_verdict_as_visual_target():
    out = temporal_output()
    loss = compute_temporal_localization_loss([out], torch.tensor([1.]), torch.tensor([[1., 0., 0.]]), [None])
    loss.backward()
    assert torch.equal(out.forensic_tubelet_logits.grad, torch.zeros(2))
    assert (out.context_tubelet_logits.grad >= 0).all()
    generated_true = temporal_output()
    loss = compute_temporal_localization_loss([generated_true], torch.tensor([0.]), torch.zeros(1, 3),
                                              [None], visual_targets=torch.tensor([1.]))
    loss.backward()
    assert (generated_true.forensic_tubelet_logits.grad < 0).any()


def test_teacher_keeps_grounded_reason_with_unknown_mechanisms(tmp_path):
    record = make_record(tmp_path, evidence=[{'reference': 'ev1', 'text': 'The supplied article refutes the claim.'}])
    record, _ = filter_record_evidence(record)
    teacher = {'sample_id': 'one', 'evidence_hash': evidence_fingerprint(record),
        'decision': {'verdict': 'fake', 'reason': 'The claim conflicts with ev1.', 'evidence_refs': ['ev1'],
                     'mechanism_findings': [{'mechanism': 'textual', 'target': .8, 'evidence_refs': ['ev1']}]},
        'route': {'selected_skills': ['Check_visual_manipulation']}}
    path = tmp_path/'teacher.jsonl'; write_rows(path, [teacher])
    output = tmp_path/'distill.jsonl'
    calibration = {'groups': {'explanation': {'weight': .75}, 'textual': {'weight': .6}}}
    export_distillation_manifest([record], output, path, calibration=calibration)
    result = read_rows(output)[0]
    assert result['explanation_weight'] == .75
    assert result['distill_target']['findings'] == teacher['decision']['reason']
    assert result['mechanism_targets'] == [.8, None, None]
    assert result['mechanism_weights'] == [.6, 0, 0]
    dataset = DSVAVideoDataset(output, num_frames=4, target_hw=(56, 56))
    model, tok = tiny_model()
    batch = _build_collator_for_model(model, tok, 768, True)([dataset[0]])
    out = _forward_batch(model, batch)
    assert out.loss_breakdown.metrics['loss_verdict'] > 0
    assert out.loss_breakdown.metrics['loss_explanation'] > 0
    assert result['authentic_pixels'] is None


def test_teacher_cannot_reuse_explanation_from_removed_evidence(tmp_path):
    record = make_record(tmp_path, evidence=[{'reference': 'bad', 'url': 'https://snopes.com/fact-check/x', 'text': 'False'}])
    teacher = {'sample_id': 'one', 'input_hash': digest(model_input(record)),
               'decision': {'verdict': 'fake', 'reason': 'Snopes says false.', 'evidence_refs': ['bad']}}
    path = tmp_path/'teacher.jsonl'; write_rows(path, [teacher])
    output = tmp_path/'output.jsonl'
    export_distillation_manifest([record], output, path, calibration={'groups': {'explanation': {'weight': 1}}})
    row = read_rows(output)[0]
    assert row['explanation_weight'] == 0
    assert 'findings' not in row['distill_target']
    assert row['distill_target']['verdict'] == 'fake'


def test_calibration_uses_human_training_audits_only():
    rows = [{'sample_id': str(i), 'split': 'train', 'review_source': 'human',
             'group': 'explanation', 'correct': i != 0} for i in range(5)]
    result = calibrate_teacher_reliability(rows)
    assert result['groups']['explanation']['weight'] == pytest.approx(5/7)
    with pytest.raises(ValueError):
        calibrate_teacher_reliability([dict(rows[0], split='test')])


def test_strict_cutoff_blocks_undated_and_same_day_future():
    record = {'publish_timestamp': 100000., 'evidence': [
        {'reference': 'unknown', 'text': 'Unknown'}, {'reference': 'future', 'date': 100001, 'text': 'Future'},
        {'reference': 'valid', 'date': 99999, 'text': 'Past'}],
        'frozen_search': {'observation': {'sources': [
            {'link': 'https://example.com/x', 'date': 100001}, {'link': 'https://example.com/y'}]},
            'trace': {'result': {'response': 'unfiltered answer'}}}}
    cleaned, stats = filter_record_evidence(record)
    assert [r['reference'] for r in cleaned['evidence']] == ['valid']
    assert cleaned['frozen_search']['observation']['sources'] == []
    assert 'result' not in cleaned['frozen_search']['trace']
    assert stats['dropped_temporal'] == 4


def test_split_requests_reject_missing_membership_and_audio_not_visual(tmp_path):
    path = tmp_path/'ravm.json'
    path.write_text(json.dumps([{'id': 'a', 'claim': 'Speech changed', 'label': 'fake', 'attribution': ['audio']}]))
    with pytest.raises(ValueError, match='membership'):
        load_ravm(path, tmp_path, split='train')
    row = load_ravm(path, tmp_path)[0]
    assert row['mechanism_targets'][1] == 0
    assert row['audio_manipulation'] is True
    assert row['visual_manipulation_target'] is None


def test_groundlie_official_csv_schema_does_not_treat_speech_times_as_visual(tmp_path):
    import csv
    path = tmp_path/'groundlie.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['video_id', 'video_date', 'title', 'first_level_annotation',
            'second_level_annotation', 'video_transcript', 'false_speech_temporal', 'temporal_edit_location'])
        writer.writeheader(); writer.writerow({'video_id': '183204', 'video_date': '20171018.0', 'title': 'Test',
            'first_level_annotation': 'Fake', 'second_level_annotation': "['false_title', 'false_speech']",
            'video_transcript': 'Test speech', 'false_speech_temporal': '[[0, 10.17536]]', 'temporal_edit_location': '[]'})
    row = load_groundlie360(path, tmp_path)[0]
    assert row['mechanism_targets'] == [1, 0, 0]
    assert row['transcript']['text'] == 'Test speech'
    assert row['publish_timestamp'] == 1508284800
    assert row['temporal_spans'] == []
    assert row['authentic_pixels'] is None


def test_split_audit_detects_renamed_content_and_event_overlap(tmp_path):
    a = tmp_path/'a.mp4'; b = tmp_path/'b.mp4'; a.write_bytes(b'same media'); b.write_bytes(a.read_bytes())
    with pytest.raises(ValueError, match='video_sha256'):
        audit_splits({'train': [{'sample_id': 'a', 'video_path': str(a)}],
                      'val': [{'sample_id': 'b', 'video_path': str(b)}]})
    with pytest.raises(ValueError, match='event'):
        audit_splits({'train': [{'sample_id': 'a', 'event_group_id': 'same'}],
                      'val': [{'sample_id': 'b', 'event_group_id': 'same'}]})


def test_raw_sampling_uses_adjacent_pairs_and_unknown_caches_have_no_fake_times(tmp_path):
    import cv2
    path = tmp_path/'raw.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 4., (56, 56))
    for i in range(6):
        writer.write(np.full((56, 56, 3), i*30, dtype=np.uint8))
    writer.release()
    record = make_record(tmp_path, video_path=str(path))
    sample = sample_record_video(record, 4, (56, 56))
    assert sample.source_indices == [0, 1, 4, 5]
    assert sample.times == [0., .25, 1., 1.25]
    assert sample.exact_windows == [[0., .5], [1., 1.5]]
    del record['video_path']
    for frame in record['frames']:
        frame['time_seconds'] = None
    dataset = DSVAVideoDataset([record], num_frames=16, target_hw=(56, 56))
    item = dataset[0]
    assert item['frame_times'] == [None]*4
    assert item['tubelet_intervals'] is None
    assert item['pixel_residuals'].abs().sum() == 0


def test_pixel_mask_context_encoding_is_invariant_to_hidden_pixels(tmp_path):
    boxes = [{'frame_index': i, 'x1': 0., 'x2': 1., 'y1': 0., 'y2': .5, 'text': 'overlay'} for i in range(4)]
    records = []
    for sid, banner in [('a', 0), ('b', 255)]:
        records.append({'sample_id': sid, 'claim': 'Same claim', 'expected_verdict': 'fake',
                        'frames': make_frames(tmp_path/sid, overlay=banner), 'ocr': {'text': 'same OCR', 'boxes': boxes}})
    dataset = DSVAVideoDataset(records, num_frames=4, target_hw=(56, 56))
    a, b = dataset[0], dataset[1]
    assert not torch.equal(a['pixel_values_video'], b['pixel_values_video'])
    assert torch.equal(a['context_pixel_values_video'], b['context_pixel_values_video'])
    model, tok = tiny_model(); model.eval()
    collate = _build_collator_for_model(model, tok, 768, False)
    batch = collate([a, b])
    with torch.no_grad():
        out = _forward_batch(model, batch)
    assert torch.equal(out.dsva_outputs[0].context_llm_tokens, out.dsva_outputs[1].context_llm_tokens)


def test_context_curve_depends_on_claim_and_native_token_ablation_works(tmp_path):
    a = make_record(tmp_path)
    b = copy.deepcopy(a); b['sample_id'] = 'two'; b['claim'] = 'A different claim about this footage'
    dataset = DSVAVideoDataset([a, b], num_frames=4, target_hw=(56, 56))
    model, tok = tiny_model(native=False); model.eval()
    batch = _build_collator_for_model(model, tok, 768, False)([dataset[0], dataset[1]])
    assert not (batch['input_ids'] == model.base_model.config.video_token_id).any()
    with torch.no_grad():
        out = _forward_batch(model, batch)
    assert not torch.equal(out.dsva_outputs[0].context_tubelet_logits, out.dsva_outputs[1].context_tubelet_logits)


def test_invalid_output_is_not_replaced_with_a_class_and_failures_count():
    for raw in ('', '{}', '{"verdict": "fake", "key_timestamps": [3, 1]}'):
        parsed = parse_structured_prediction(raw, [1., 1., 1.])
        assert parsed['verdict'] is None
        assert not parsed['parsed_ok']
    metrics = compute_evaluation_metrics([
        {'expected_verdict': 'fake', 'decision': {'verdict': None, 'parsed_ok': False}},
        {'expected_verdict': 'real', 'decision': {'verdict': 'real', 'parsed_ok': True}},
    ])
    assert metrics['accuracy'] == .5 and metrics['coverage'] == .5
    assert metrics['fake']['recall'] == 0
    assert metrics['attribution']['macro_f1'] is None
    assert _extract_contiguous_intervals([.1], 10, tubelet_intervals=[[2, 3]]) == []
    assert compute_intervals_iou([[.0001, .0002]], [[.0001, .0002]], 10000) == 1.


def test_partial_accumulation_and_checkpoint_resume_are_exact(tmp_path):
    records = [make_record(tmp_path, sid=str(i), verdict='real' if i%2 else 'fake', shade=50+i*20) for i in range(3)]
    dataset = DSVAVideoDataset(records, num_frames=4, target_hw=(56, 56), is_train=True)
    config = DSVATrainConfig(output_dir=str(tmp_path/'reference'), epochs=2, grad_accum_steps=2,
        batch_size=1, precision='fp32', image_size=56, num_frames=4,
        gradient_checkpointing=False, checkpoint_every=1)
    reference, tok = tiny_model()
    result = train_dsva_loop(reference, tok, dataset, None, config)
    assert result['completed_steps'] == 4
    interrupted, tok2 = tiny_model()
    interrupted_config = replace(config, output_dir=str(tmp_path/'interrupted'))
    from . import train_dsva as training
    original_save = training._save_training_state
    def interrupt_after_save(*args, **kwargs):
        original_save(*args, **kwargs)
        if Path(args[1]).name == 'last' and args[8] == 1:
            raise InterruptedError('Simulated allocation stop')
    with patch.object(training, '_save_training_state', side_effect=interrupt_after_save):
        with pytest.raises(InterruptedError):
            train_dsva_loop(interrupted, tok2, dataset, None, interrupted_config)
    resumed, tok3 = tiny_model()
    resumed_config = replace(interrupted_config, resume_from=str(tmp_path/'interrupted'/'last'))
    final = train_dsva_loop(resumed, tok3, dataset, None, resumed_config)
    assert final['completed_steps'] == 4
    for (name, a), (_, b) in zip(reference.named_parameters(), resumed.named_parameters()):
        if a.requires_grad:
            assert torch.allclose(a, b, atol=1e-7), name


def test_video_mrope_uses_exact_nonuniform_window_times(tmp_path):
    record = make_record(tmp_path)
    dataset = DSVAVideoDataset([record], num_frames=4, target_hw=(56, 56))
    item = dataset[0]
    item['video_tubelet_times'] = torch.tensor([0., .4])
    model, tok = tiny_model(); model.eval()
    batch = _build_collator_for_model(model, tok, 768, False)([item])
    captured = {}
    def capture(module, args, kwargs):
        captured['positions'] = kwargs['position_ids'].detach().clone()
    handle = model.base_model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.no_grad():
            _forward_batch(model, batch)
    finally:
        handle.remove()
    indices = (batch['input_ids'][0] == model.base_model.config.video_token_id).nonzero().flatten()
    positions = captured['positions'][0, 0, indices]
    expected = round(.4*model.base_model.config.vision_config.tokens_per_second)
    assert int(positions[4]-positions[0]) == expected
    assert int(captured['positions'][:, 0, int(indices[-1])+1].min()) > int(captured['positions'][:, 0, indices].max())


def test_lora_only_control_trains_only_lora(tmp_path):
    base, tok = build_tiny_qwen25vl()
    f, c = register_dsva_special_tokens(tok, base)
    model = Qwen25VLWithDSVA(base, DSVAConfig(adapter_dim=32, num_layers=1, num_heads=4,
        enabled=False), f, c, lora_rank=4, lora_dropout=0)
    dataset = DSVAVideoDataset([make_record(tmp_path)], num_frames=4, target_hw=(56, 56))
    batch = _build_collator_for_model(model, tok, 768, True)([dataset[0]])
    out = _forward_batch(model, batch)
    out.loss.backward()
    assert not out.dsva_outputs
    assert not (batch['input_ids'] == f).any()
    assert all('lora_' in name for name, p in model.named_parameters() if p.requires_grad)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in model.named_parameters() if 'lora_' in n)


def test_fp16_lora_has_fp32_master_gradients():
    from .lora import LoRALinear
    layer = LoRALinear(torch.nn.Linear(4, 4).half(), rank=2)
    layer(torch.ones(1, 4, dtype=torch.float16)).float().sum().backward()
    assert layer.lora_A.dtype == torch.float32
    assert layer.lora_B.grad.dtype == torch.float32


def test_perceptual_audit_finds_renamed_reencoded_media(tmp_path):
    import cv2
    from .audit import fingerprint_media
    a, b = tmp_path/'a.avi', tmp_path/'b.avi'
    writer = cv2.VideoWriter(str(a), cv2.VideoWriter_fourcc(*'MJPG'), 4, (56, 56))
    for i in range(6):
        frame = np.full((56, 56, 3), 50+i*10, dtype=np.uint8)
        frame[:, i*4:i*4+10] = 240
        writer.write(frame)
    writer.release()
    b.write_bytes(a.read_bytes()+b'trailing container metadata')
    rows = fingerprint_media([{'sample_id': 'a', 'video_path': str(a)}, {'sample_id': 'b', 'video_path': str(b)}])
    assert rows[0]['video_sha256'] != rows[1]['video_sha256']
    report = audit_splits({'train': [rows[0]], 'test': [rows[1]]})
    assert report['near_duplicate_candidates']


def test_teacher_input_hash_changes_with_claim_and_media(tmp_path):
    record = make_record(tmp_path)
    fingerprint = evidence_fingerprint(record)
    changed = copy.deepcopy(record); changed['claim'] = 'A different caption'
    assert evidence_fingerprint(changed) != fingerprint
    Path(record['frames'][0]['path']).write_bytes(b'changed image bytes')
    assert evidence_fingerprint(record) != fingerprint


def test_malformed_teacher_metadata_does_not_drop_verdict_example(tmp_path):
    record = make_record(tmp_path)
    teacher = {'sample_id': 'one', 'evidence_hash': evidence_fingerprint(record),
               'decision': {'verdict': 'fake', 'reason': 'Unreliable reason',
                            'evidence_refs': [{'invalid': 'type'}], 'mechanism_findings': ['bad entry']}}
    path = tmp_path/'teacher.jsonl'; write_rows(path, [teacher])
    output = tmp_path/'out.jsonl'
    export_distillation_manifest([record], output, path)
    assert read_rows(output)[0]['distill_target'] == {'verdict': 'fake'}
