"""Component checks. Model, media and training checks require DSVA_RUN_CLUSTER_TESTS=1."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ..video.annotations import visual_evidence_supervision
from ..video.data import load_groundlie360
from .banner_detector import (
    BannerClassifier,
    classify_ocr_boxes,
    compute_ocr_box_features,
    format_separated_ocr_text,
    render_synthetic_banner_on_frames,
    train_banner_classifier_from_samples,
)
from .dataset import DSVACollator, build_causal_prompt_blocks, patchify_video_qwen25vl
from .dsva_adapter import DSVAConfig
from .dsva_qwen_vl import Qwen25VLWithDSVA, get_vis_status_token_id, register_dsva_special_tokens
from .overlay_mask import OCRBox
from .temporal_selector import (
    ClaimTemporalSelector,
    extract_and_cache_video_scan,
    load_video_scan_cache,
    mask_banner_pixels_on_frame,
    plan_scan_frame_indices,
)
from .test_learning import build_tiny_qwen25vl


class V2ComponentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_groundlie360_non_exclusive_visual_targets_and_spans(self) -> None:
        vids = self.root / 'vids'
        vids.mkdir()
        rows = [
            {
                'video_id': 'g_both',
                'title': 'Claim with one contradicted part and one unsupported part',
                'veracity': 'fake',
                'split': 'train',
                'fake_types': ['contradictory_content', 'unsupported_content'],
                'contradictory_span': 'Miami airport',
                'unsupported_span': '500 flights cancelled',
            },
            {
                'video_id': 'g_real',
                'title': 'Authentic news report with possible generic B-roll',
                'veracity': 'real',
                'split': 'train',
                'fake_types': [],
            },
        ]
        ann = self.root / 'gl.json'
        ann.write_text(json.dumps(rows), encoding='utf-8')
        loaded = load_groundlie360(ann, vids, split='train')

        # Both contradictory AND unsupported can be 1.0 simultaneously
        self.assertEqual(loaded[0]['visual_evidence_targets'], [1.0, 1.0])
        self.assertEqual(loaded[0]['visual_evidence_weights'], [1.0, 1.0])
        self.assertEqual(loaded[0]['disputed_text_spans']['contradictory_span'], 'Miami airport')
        self.assertEqual(loaded[0]['disputed_text_spans']['unsupported_span'], '500 flights cancelled')

        # Real clip: contradicts=0.0, unsupported=None (never assumes B-roll is visually supported)
        t_real, w_real = visual_evidence_supervision(loaded[1])
        self.assertEqual(t_real, [0.0, None])
        self.assertEqual(w_real, [1.0, 0.0])

    @unittest.skipUnless(os.environ.get('DSVA_RUN_CLUSTER_TESTS') == '1', 'Run model/media checks on the cluster')
    def test_banner_features_synthetic_boxes_and_text_separation(self) -> None:
        # 6 frames with an explicit shot cut between frame 2 and frame 3
        frames = np.zeros((6, 224, 224, 3), dtype=np.uint8)
        frames[:3] = 20
        frames[3:] = 220

        aug, syn_boxes = render_synthetic_banner_on_frames(frames, 'MIAMI AIRPORT UNDERWATER', seed=7, position='top')
        self.assertEqual(aug.shape, frames.shape)

        # Combine pasted top banner (persists across shot cut) with moving scene bus text
        per_frame: list[list[OCRBox]] = []
        for t in range(6):
            moving = OCRBox(x1=0.05 + 0.14 * t, y1=0.62, x2=0.22 + 0.14 * t, y2=0.74, text='MEXICO TERMINAL 2', frame_index=t)
            per_frame.append(syn_boxes[t] + [moving])

        feats = compute_ocr_box_features(per_frame, frames_rgb=aug)
        # Banner feature[7] (cross_cut_persistence) == 1.0 while moving bus feature[7] == 0.0
        self.assertEqual(feats[0][0][7], 1.0)
        self.assertEqual(feats[0][1][7], 0.0)

        # Train tiny BannerClassifier on exact synthetic banner vs moving scene boxes and verify save/load
        flat_x = [f for frame_f in feats for f in frame_f]
        flat_y = [1.0 if i == 0 else 0.0 for frame_f in feats for i in range(len(frame_f))]
        ckpt = self.root / 'banner_clf.pt'
        summary = train_banner_classifier_from_samples(flat_x, flat_y, ckpt, epochs=60)
        self.assertGreaterEqual(summary['train_accuracy'], 0.99)

        loaded_clf = BannerClassifier.load(ckpt)
        ovl_boxes, scene_boxes = classify_ocr_boxes(per_frame, frames_rgb=aug, banner_classifier=loaded_clf)
        self.assertTrue(all(len(b) == 1 for b in ovl_boxes))
        self.assertTrue(all(len(b) == 1 and b[0].text == 'MEXICO TERMINAL 2' for b in scene_boxes))

        in_scene_txt, overlay_txt = format_separated_ocr_text(ovl_boxes, scene_boxes, frame_times=[float(t) for t in range(6)])
        self.assertIn('MEXICO TERMINAL 2', in_scene_txt)
        self.assertNotIn('MIAMI AIRPORT', in_scene_txt)
        self.assertIn('MIAMI AIRPORT', overlay_txt)

    @unittest.skipUnless(os.environ.get('DSVA_RUN_CLUSTER_TESTS') == '1', 'Run model/media checks on the cluster')
    def test_scan_cap_for_long_videos_and_temporal_selector_st_gates(self) -> None:
        # 10-minute (600s) 30fps video must cap cleanly at <= 300 scan frames
        idx_10m, times_10m = plan_scan_frame_indices(total_frames=600 * 30, fps=30.0, scan_fps=1.0, max_scan_frames=300)
        self.assertLessEqual(len(idx_10m), 300)
        self.assertEqual(len(idx_10m), len(times_10m))

        # Banner pixel masking reduces unmasked_ratio proportionally and paints grey (127)
        rgb = np.full((56, 56, 3), 240, dtype=np.uint8)
        masked, ratio = mask_banner_pixels_on_frame(rgb, [OCRBox(x1=0.0, y1=0.0, x2=1.0, y2=0.25)])
        self.assertAlmostEqual(ratio, 0.75, places=2)
        self.assertTrue(np.all(masked[:14] == 127))
        self.assertTrue(np.all(masked[14:] == 240))

        # Straight-through gates: forward == 1.0 identically, backward updates selector parameters
        torch.manual_seed(0)
        selector = ClaimTemporalSelector(scan_dim=64, llm_dim=64, selector_dim=32, num_heads=4, num_layers=1)
        selector.train()
        sel = selector(
            scan_features=torch.randn(20, 64),
            scan_times=torch.linspace(0.0, 19.0, 20),
            unmasked_ratios=torch.ones(20),
            claim_embed=torch.randn(64),
            top_k=4,
        )
        self.assertEqual(tuple(sel.selected_indices.shape), (4,))
        self.assertTrue(torch.allclose(sel.st_gates, torch.ones(4)))
        (sel.st_gates * torch.tensor([1.0, 2.0, 3.0, 4.0])).sum().backward()
        self.assertGreater(float(selector.score_head[1].weight.grad.norm().item()), 0.0)

        # Compact fp16 scan cache roundtrip on a synthetic raw video
        import cv2
        avi = self.root / 'clip.avi'
        writer = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*'MJPG'), 4.0, (56, 56))
        for i in range(8):
            writer.write(np.full((56, 56, 3), 20 + i * 20, dtype=np.uint8))
        writer.release()

        cache_pt = self.root / 'clip.scan.pt'
        extract_and_cache_video_scan(
            video_path=avi,
            cache_path=cache_pt,
            encode_frames_fn=lambda arr: torch.zeros((len(arr), 64), dtype=torch.float32),
            ocr_backend='none',
        )
        loaded = load_video_scan_cache(cache_pt)
        self.assertEqual(loaded['features'].shape[1], 64)
        self.assertEqual(len(loaded['source_frame_indices']), loaded['features'].shape[0])

    @unittest.skipUnless(os.environ.get('DSVA_RUN_CLUSTER_TESTS') == '1', 'Run model/media checks on the cluster')
    def test_causal_vis_status_zero_leakage_and_claim_conditioned_gradients(self) -> None:
        base_model, tokenizer = build_tiny_qwen25vl()
        for_id, ctx_id = register_dsva_special_tokens(tokenizer, base_model)
        vis_id = get_vis_status_token_id(tokenizer)
        self.assertIsNotNone(vis_id)

        dsva_cfg = DSVAConfig(
            adapter_dim=32,
            num_forensic_queries=4,
            num_context_queries=4,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
            use_forensic_stream=False,
            use_claim_conditioning=True,
            use_temporal_selector=True,
            selector_dim=32,
            include_native_video_tokens=False,
        )
        wrapper = Qwen25VLWithDSVA(
            base_model=base_model,
            dsva_config=dsva_cfg,
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            vis_status_token_id=vis_id,
            lora_rank=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
        )
        collator = DSVACollator(
            tokenizer=tokenizer,
            video_token_id=int(base_model.config.video_token_id),
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            vision_start_token_id=int(base_model.config.vision_start_token_id),
            vision_end_token_id=int(base_model.config.vision_end_token_id),
            num_forensic_queries=0,
            num_context_queries=4,
            include_labels=True,
            include_native_video_tokens=False,
            vis_status_token_id=vis_id,
        )

        frames = np.random.RandomState(3).randint(0, 255, size=(4, 56, 56, 3), dtype=np.uint8)
        pvv, thw = patchify_video_qwen25vl(frames)
        scan_f = torch.randn(6, 64)
        scan_t = torch.linspace(0.0, 5.0, 6)
        scan_u = torch.ones(6)

        rec = {'claim': 'Flood hits Miami airport runway', 'expected_verdict': 'fake', 'transcript': {'text': 'Original speech'}}
        b1_a, b2_a = build_causal_prompt_blocks(rec, 'MEXICO TERMINAL 2', 'MIAMI FLOOD', 'Reuters: Miami dry.', [0.0, 1.0, 2.0, 3.0])
        # Prompt B keeps Block 1 identical but completely changes overlay, audio, and web evidence in Block 2!
        rec_b = {'claim': 'Flood hits Miami airport runway', 'expected_verdict': 'fake', 'transcript': {'text': 'TOTALLY DIFFERENT SPEECH'}}
        b1_b, b2_b = build_causal_prompt_blocks(rec_b, 'MEXICO TERMINAL 2', 'DIFFERENT BANNER', 'BBC: OPPOSITE WEB ARTICLE!', [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(b1_a, b1_b)
        self.assertNotEqual(b2_a, b2_b)

        base_item = {
            'sample_id': 's1', 'dataset': 'groundlie360', 'claim_text': rec['claim'], 'expected_verdict': 'fake',
            'verdict_target': 1.0, 'mechanism_targets': [-1.0, -1.0, -1.0], 'mechanism_weights': [0.0, 0.0, 0.0],
            'visual_evidence_targets': [1.0, 0.0], 'visual_evidence_weights': [1.0, 1.0],
            'visual_target': -1.0, 'authentic_pixels': None, 'temporal_mask': {}, 'temporal_spans': [],
            'duration_seconds': 4.0, 'second_per_grid_t': 2.0,
            'pixel_values_video': pvv, 'context_pixel_values_video': pvv, 'video_grid_thw': thw,
            'pixel_residuals': None, 'overlay_mask': torch.zeros((2, 4)), 'adjacent_tubelets': torch.tensor([False, True]),
            'scan_features': scan_f, 'scan_times': scan_t, 'scan_unmasked_ratios': scan_u,
            'banner_paired_context_pixels': pvv, 'banner_paired_overlay_mask': torch.zeros((2, 4)),
            'text_visual_block': b1_a, 'text_context_block': b2_a, 'text_body': b1_a + b2_a,
            'target_text': '{"verdict":"fake"}', 'explanation_weight': 0.0,
        }
        item_b = {**base_item, 'text_visual_block': b1_b, 'text_context_block': b2_b, 'text_body': b1_b + b2_b}

        wrapper.eval()
        def add_selection(batch):
            with torch.no_grad():
                claim = wrapper.base_model.model.get_input_embeddings()(batch['claim_input_ids'][0]).float().mean(0)
            batch['temporal_selections'] = [wrapper.temporal_selector(scan_f, scan_t, scan_u, claim, top_k=2)]
            return batch
        with torch.no_grad():
            batch_a = add_selection(collator([base_item]))
            batch_b = add_selection(collator([item_b]))
            out_a = wrapper(**{k: v for k, v in batch_a.items() if k in wrapper.forward.__code__.co_varnames})
            out_b = wrapper(**{k: v for k, v in batch_b.items() if k in wrapper.forward.__code__.co_varnames})
        # Causal zero-leakage proof: changing overlays, audio, and web evidence has ZERO effect on visual_evidence_logits!
        self.assertIsNotNone(out_a.visual_evidence_logits)
        self.assertTrue(torch.allclose(out_a.visual_evidence_logits, out_b.visual_evidence_logits, atol=1e-6))

        # Single backward check (no optimizer/training loop): gradients flow into selector, claim_query_proj, visual_evidence_head
        wrapper.train()
        batch_a = add_selection(collator([base_item]))
        out_train = wrapper(**{k: v for k, v in batch_a.items() if k in wrapper.forward.__code__.co_varnames})
        # This fixture has no explanation. Check the verdict path independently of
        # the null/visual auxiliary losses, which could hide a disconnected selector.
        self.assertEqual(out_train.loss_breakdown.metrics['loss_explanation'], 0.0)
        verdict_grads = torch.autograd.grad(out_train.loss_breakdown.gen_loss,
            tuple(wrapper.temporal_selector.score_head.parameters()), retain_graph=True, allow_unused=True)
        self.assertTrue(any(g is not None and bool(torch.isfinite(g).all()) and float(g.norm()) > 0
                            for g in verdict_grads))
        out_train.loss.backward()
        self.assertIsNone(wrapper.base_model.model.visual.patch_embed.proj.weight.grad)
        self.assertGreater(float(wrapper.visual_evidence_head[1].weight.grad.norm().item()), 0.0)
        self.assertGreater(float(wrapper.dsva.claim_query_proj.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(wrapper.temporal_selector.score_head[1].weight.grad.norm().item()), 0.0)


if __name__ == '__main__':
    unittest.main()
