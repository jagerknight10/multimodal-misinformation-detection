"""Static/control-flow regressions. No model training, model execution or media decoding."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from . import __main__ as cli
from .banner_detector import synthetic_word_boxes
from .dataset import DSVACollator
from .dsva_adapter import compute_temporal_localization_loss
from .dsva_qwen_vl import Qwen25VLWithDSVA
from .eval_dsva import compute_evaluation_metrics
from .overlay_mask import OCRBox
from .temporal_selector import ClaimTemporalSelector, extract_and_cache_video_scan, load_video_scan_cache
from .train_dsva import _check_training_gradients, prepare_temporal_batch
from .audit import visual_label_coverage
from ..video.data import file_digest


def test_selected_scan_indices_control_decoded_source_windows():
    selector = Mock(training=False)
    selected = NS(selected_indices=torch.tensor([1, 3]))
    selector.return_value = selected
    model = NS(temporal_selector=selector, dsva_config=NS(enabled=True),
               parameters=lambda: iter([torch.zeros(1)]),
               base_model=NS(config=NS(_commit_hash=None), model=NS(
                   get_input_embeddings=lambda: lambda ids: torch.zeros(len(ids), 2))))
    collator = Mock(pad_token_id=0)
    collator._encode_text.return_value = [1, 2]
    collator.return_value = {'input_ids': torch.ones(1, 3, dtype=torch.long)}
    dataset = NS(num_frames=4, materialize_item=Mock(return_value={'sample_id': 'a'}))
    scan = dict(features=torch.zeros(4, 2), times=torch.arange(4), unmasked_ratios=torch.ones(4),
                source_frame_indices=[0, 30, 60, 90])
    batch = {'deferred_items': [dict(claim_text='Claim', dataset_index=7, scan_data=scan)]}
    with patch('mmmisinfo.learning.train_dsva._build_collator_for_model', return_value=collator):
        result = prepare_temporal_batch(model, None, batch, dataset)
    dataset.materialize_item.assert_called_once_with(7, scan_data=scan, anchor_indices=[30, 90])
    assert result['temporal_selections'][0] is selected


def _mock_visual_forward(original_value):
    """Duck-type the wrapper with constant functions instead of neural networks."""
    grid = torch.tensor([[1, 1, 1]])
    cfg = NS(video_token_id=99, vision_config=NS(spatial_merge_size=1, tokens_per_second=1))
    language = Mock(side_effect=lambda **kw: NS(last_hidden_state=kw['inputs_embeds'].cumsum(dim=1), past_key_values=None))
    embed = lambda ids: torch.zeros((*ids.shape, 2))
    video_fn = lambda pixels, grids: [pixels.reshape(1, 1).expand(1, 2)]
    vl = NS(get_input_embeddings=lambda: embed, get_video_features=video_fn, language_model=language)
    output = NS(forensic_llm_tokens=torch.empty(0, 2), context_llm_tokens=torch.zeros(1, 2),
                context_frame_features=None)
    wrapper = NS(base_model=NS(model=vl, config=cfg, lm_head=lambda h: torch.zeros(*h.shape[:2], 3)),
                 dsva_config=NS(enabled=True, context_encoding='pixel-mask', vision_dim=2, use_forensic_stream=False),
                 dsva=Mock(return_value=output), temporal_selector=None,
                 forensic_token_id=100, context_token_id=101, vis_status_token_id=102,
                 attrib_head=lambda h: torch.zeros(len(h), 3), visual_evidence_head=lambda h: h,
                 _compute_position_ids=lambda **kw: None,
                 _resolve_prompt_last_indices=lambda **kw: torch.tensor([3]))
    result = Qwen25VLWithDSVA.forward(wrapper, input_ids=torch.tensor([[99, 101, 102, 1]]),
        pixel_values_videos=torch.tensor([original_value]), context_pixel_values_videos=torch.tensor([2.]),
        video_grid_thw=grid, vis_status_indices=torch.tensor([2]))
    return result, language.call_args.kwargs['inputs_embeds']


def test_native_prefix_uses_clean_view_under_banner_pixel_changes():
    a, emb_a = _mock_visual_forward(9.)
    b, emb_b = _mock_visual_forward(90.)
    assert torch.equal(emb_a, emb_b)
    assert torch.equal(emb_a[0, 0], torch.tensor([2., 2.]))
    assert torch.equal(a.visual_evidence_logits, b.visual_evidence_logits)


def test_unsupported_video_label_creates_no_temporal_conflict_target():
    out = NS(forensic_tubelet_logits=torch.zeros(2), context_tubelet_logits=torch.zeros(2))
    args = ([out], torch.tensor([1.]), torch.tensor([[0., 0., 1.]]))
    assert float(compute_temporal_localization_loss(*args, [{}])) == 0
    assert float(compute_temporal_localization_loss(*args, [{'context': torch.ones(2)}])) > 0


def test_context_dropout_masks_all_generation_tokens():
    collator = DSVACollator.__new__(DSVACollator)
    collator._encode_text = lambda text: list(range(len(text)))
    collator.im_end_token_id = 7
    item = {'target_text': '{"verdict":"fake"}', 'verdict_weight': 0., 'explanation_weight': 0.}
    _, verdict, explanation = collator._target(item)
    assert not any(verdict) and not any(explanation)


def test_null_probability_matches_binary_supervision():
    fake = NS(null_token=torch.zeros(1, 1, 4), selector_dim=4, training=False,
              frame_proj=lambda x: torch.zeros(len(x), 4), claim_proj=lambda x: torch.zeros(4),
              temporal_encoder=lambda x: x, score_head=lambda x: torch.full((1, len(x[0]), 1), 10.))
    out = ClaimTemporalSelector.forward(fake, torch.zeros(300, 2), torch.arange(300),
                                        torch.ones(300), torch.zeros(2), top_k=8)
    assert float(out.null_prob) > .999
    assert out.soft_weights.shape == (8, 300)
    assert torch.allclose(out.soft_weights.sum(dim=1), torch.ones(8))


def test_cache_checks_video_and_classifier_identity(tmp_path):
    source = tmp_path/'placeholder.mp4'
    source.write_bytes(b'placeholder only, never decoded')
    cache = tmp_path/'cache.pt'
    torch.save({'scan_version': 2, 'metadata': {'video_sha256': file_digest(source), 'banner_clf_sha256': None},
                'features_fp16': torch.zeros(2, 4, dtype=torch.float16), 'times': [0., 1.],
                'source_frame_indices': [0, 30], 'unmasked_ratios': [1., 1.], 'fps': 30., 'duration': 2.}, cache)
    assert load_video_scan_cache(cache, source)['features'].shape == (2, 4)
    with pytest.raises(ValueError, match='classifier'):
        load_video_scan_cache(cache, source, NS(checkpoint_sha256='different'))
    source.write_bytes(b'changed placeholder')
    with pytest.raises(ValueError, match='video changed'):
        load_video_scan_cache(cache, source)


def test_stale_scan_settings_trigger_rebuild(tmp_path):
    source = tmp_path/'placeholder.mp4'
    source.write_bytes(b'never decoded')
    cache = tmp_path/'cache.pt'
    torch.save({'scan_version': 2, 'metadata': {}}, cache)
    with patch('cv2.VideoCapture', side_effect=RuntimeError('rebuild needed')):
        with pytest.raises(RuntimeError, match='rebuild needed'):
            extract_and_cache_video_scan(source, cache, lambda frames: None, scan_fps=2.)


def test_scan_cli_fails_when_preparation_fails(tmp_path):
    video = tmp_path/'placeholder.mp4'
    video.touch()
    model = NS(eval=lambda: None, config=NS(vision_config=NS(patch_size=14, spatial_merge_size=2)))
    captured = []
    with patch.object(cli, 'read_rows', return_value=[{'sample_id': 'a', 'video_path': str(video)}]), \
         patch.object(cli, 'write_rows', side_effect=lambda p, rows: captured.extend(rows)), \
         patch.object(cli, 'make_qwen_vit_frame_encoder'), \
         patch.object(cli, 'extract_and_cache_video_scan', side_effect=RuntimeError('OCR unavailable')), \
         patch('torch.cuda.is_available', return_value=False), \
         patch('transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained', return_value=model):
        with pytest.raises(RuntimeError, match='1 scans failed'):
            cli.main(['scan-videos', '--manifest', 'mock', '--output', str(tmp_path/'out.jsonl'),
                      '--cache-dir', str(tmp_path/'cache')])
    assert captured[0]['scan_error'] == 'OCR unavailable'
    assert 'scan_cache_path' not in captured[0]


def test_banner_training_rejects_validation_sources():
    with patch.object(cli, 'read_rows', return_value=[{'split': 'val'}]), \
         patch.object(cli, 'train_banner_classifier_from_samples') as train:
        with pytest.raises(ValueError, match='training split'):
            cli.main(['train-banner-clf', '--manifest', 'mock', '--output', 'unused'])
        train.assert_not_called()


def test_scan_script_never_trains_a_missing_classifier(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_SUBMIT_DIR', str(tmp_path))
    script = Path(__file__).resolve().parents[2]/'scripts/slurm/01b_scan_and_banner_gpu.sbatch'
    result = subprocess.run(['bash', str(script), 'mock', 'out', 'cache', str(tmp_path/'missing.pt')],
                            capture_output=True, text=True)
    assert result.returncode == 2 and 'Train it explicitly' in result.stderr


def test_word_sized_banner_positives_are_stable_and_size_matched():
    boxes = [[OCRBox(.1, .1, .9, .3, 'Banner', i)] for i in range(4)]
    split = synthetic_word_boxes(boxes, sizes=[(.18, .06)])
    for frame in split:
        box = frame[0]
        assert box.x2-box.x1 == pytest.approx(.18)
        assert box.y2-box.y1 == pytest.approx(.06)
    assert split[0][0].clamped() == split[-1][0].clamped()


def test_banner_pair_metrics_count_failed_predictions():
    rows = [{'sample_id': c, 'evaluation_pair_id': 'a', 'evaluation_condition': c,
             'expected_verdict': 'real', 'decision': {'verdict': 'real' if c != 'banner' else None, 'parsed_ok': c != 'banner'}}
            for c in ('clean', 'neutral', 'banner')]
    paired = compute_evaluation_metrics(rows)['banner_pairs']
    assert paired['complete_source_groups'] == 1
    assert paired['accuracy'] == {'clean': 1., 'neutral': 1., 'banner': 0.}
    assert paired['neutral_to_banner_error_rate'] == 1.


def test_visual_coverage_preserves_unknown_for_truthful_broll():
    report = visual_label_coverage({'train': [
        {'dataset': 'fakevv', 'expected_verdict': 'real'},
        {'dataset': 'groundlie360', 'expected_verdict': 'fake', 'visual_evidence_targets': [1, 1]},
    ]})['train']
    assert report['fakevv']['visual_unsupported']['unknown_or_unweighted'] == 1
    assert report['groundlie360']['visual_contradiction']['positive'] == 1


def test_pair_rendering_keeps_claim_and_invalidates_old_visual_labels(tmp_path):
    import numpy as np
    from .banner_detector import make_banner_evaluation_pairs
    frame = np.zeros((56, 56, 3), dtype=np.uint8)
    cap = Mock()
    cap.isOpened.return_value = True
    cap.get.side_effect = [30., 1]
    cap.read.side_effect = [(True, frame), (False, None)]
    source = {'sample_id': 'source', 'video_path': 'mock.mp4', 'claim': 'Fixed claim',
              'expected_verdict': 'real', 'split': 'test', 'evaluation_banner_text': 'Conflicting assertion',
              'visual_evidence_targets': [0, 0], 'scan_cache_path': 'old.pt'}
    boxes = [[OCRBox(.1, .1, .9, .3, 'Banner', 0)]]
    with patch('cv2.VideoCapture', return_value=cap), patch('cv2.VideoWriter') as writer, \
         patch('cv2.cvtColor', side_effect=lambda arr, code: arr), \
         patch('mmmisinfo.learning.banner_detector.render_synthetic_banner_on_frames', return_value=(frame[None], boxes)):
        result = make_banner_evaluation_pairs([source], tmp_path)
    assert len(result) == 3 and writer.call_count == 3
    assert all(row['claim'] == 'Fixed claim' and row['expected_verdict'] == 'real' for row in result)
    assert all('scan_cache_path' not in row for row in result)
    assert result[0]['visual_evidence_targets'] == [0, 0]
    assert result[1]['visual_evidence_targets'] == result[2]['visual_evidence_targets'] == [None, None]


def _gradient_fixture():
    # Gradients are supplied as fixture values. No model or backward pass runs.
    params = {
        'base_model.layer.lora_B': NS(requires_grad=True, grad=torch.tensor([2.])),
        'dsva.context_queries': NS(requires_grad=True, grad=torch.tensor([3.])),
        'temporal_selector.score_head.weight': NS(requires_grad=True, grad=torch.tensor([4.])),
        'base_model.visual.weight': NS(requires_grad=False, grad=None),
    }
    scores = torch.tensor([1., 2., 3.], requires_grad=True)
    scores.grad = torch.tensor([.1, -.1, 0.])
    selection = NS(frame_logits=scores, selected_indices=torch.tensor([1]))
    model = NS(dsva_config=NS(enabled=True), temporal_selector=object(), named_parameters=lambda: params.items())
    return model, params, selection


def test_cluster_gradient_check_reports_each_training_path():
    model, _, selection = _gradient_fixture()
    result = _check_training_gradients(model, [selection])
    assert result['grad_norm_lora'] == 2.
    assert result['grad_norm_dsva'] == 3.
    assert result['grad_norm_selector'] == 4.
    assert result['grad_norm_selection_scores'] > 0


@pytest.mark.parametrize('failure', ['missing_selector', 'missing_scores', 'zero_scores', 'nonfinite', 'frozen'])
def test_cluster_gradient_check_rejects_disconnected_or_invalid_paths(failure):
    model, params, selection = _gradient_fixture()
    if failure == 'missing_selector':
        params['temporal_selector.score_head.weight'].grad = None
    elif failure == 'missing_scores':
        selection.frame_logits.grad = None
    elif failure == 'zero_scores':
        selection.frame_logits.grad.zero_()
    elif failure == 'nonfinite':
        params['base_model.layer.lora_B'].grad = torch.tensor([float('nan')])
    else:
        params['base_model.visual.weight'].grad = torch.ones(1)
    with pytest.raises(RuntimeError, match='gradient|Gradient'):
        _check_training_gradients(model, [selection])


@pytest.mark.parametrize('name', ['00_check_learning_gpu.sbatch', '02_train_dsva_gpu.sbatch'])
def test_cluster_scripts_dispatch_gradient_checks_and_resume(tmp_path, name):
    fake_bin = tmp_path/'bin'
    fake_bin.mkdir()
    log = tmp_path/'calls.jsonl'
    python = fake_bin/'python3'
    python.write_text(f'#!{sys.executable}\nimport json, os, sys\n'
                      'with open(os.environ["DSVA_COMMAND_LOG"], "a") as stream:\n'
                      '    stream.write(json.dumps(sys.argv[1:])+"\\n")\n')
    python.chmod(0o755)
    script = Path(__file__).resolve().parents[2]/'scripts/slurm'/name
    args = ['train.jsonl', 'val.jsonl', 'out', 'model'] if name.startswith('00') else [
        'train.jsonl', 'val.jsonl', 'out', '', 'model', 'out/last']
    env = {**os.environ, 'SLURM_SUBMIT_DIR': str(tmp_path), 'DSVA_COMMAND_LOG': str(log),
           'PATH': str(fake_bin)+os.pathsep+os.environ['PATH']}
    result = subprocess.run(['bash', str(script), *args], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    train = next(call for call in calls if call[:3] == ['-m', 'mmmisinfo.learning', 'train'])
    if name.startswith('00'):
        assert '--check-gradients' in train
        assert calls[0][:2] == ['-m', 'pytest']
        assert calls[-1] == ['-', 'out']
    else:
        assert train[train.index('--resume-from')+1] == 'out/last'


def test_training_cli_accepts_optional_gradient_check():
    args = cli.build_parser().parse_args(['train', '--train-manifest', 'mock', '--output-dir', 'out', '--check-gradients'])
    assert args.check_gradients


@pytest.mark.parametrize('failure', [None, 'invalid_generation', 'missing_source_indices'])
def test_gpu_smoke_verification_rejects_failed_evaluation(tmp_path, failure):
    script = Path(__file__).resolve().parents[2]/'scripts/slurm/00_check_learning_gpu.sbatch'
    code = script.read_text().split("<<'PYVERIFY'\n", 1)[1].split('\nPYVERIFY', 1)[0]
    (tmp_path/'train_summary.json').write_text(json.dumps({
        'completed_steps': 2, 'gradient_checks_enabled': True,
        'peak_gpu_bytes': 1024, 'elapsed_sec': 1.,
    }))
    rows = [dict(sample_id=str(i), error=None, decision={'parsed_ok': True, 'verdict': 'fake'},
                 selected_source_indices=[0, 30]) for i in range(2)]
    if failure == 'invalid_generation':
        rows[0]['decision']['parsed_ok'] = False
    elif failure == 'missing_source_indices':
        rows[0]['selected_source_indices'] = []
    (tmp_path/'validation_predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result = subprocess.run([sys.executable, '-', str(tmp_path)], input=code, capture_output=True, text=True)
    if failure is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and 'GPU evaluation failed' in result.stderr
