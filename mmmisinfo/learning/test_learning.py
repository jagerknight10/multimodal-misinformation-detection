"""Offline zero-download unit & integration tests for DSVA + Qwen2.5-VL video learning pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers.models.qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from ..video import cli as video_cli
from ..video.data import load_fakett, load_groundlie360, load_ravm, model_input, read_rows, temporal_split, write_rows
from . import __main__ as learning_cli
from .dataset import DSVACollator, DSVAVideoDataset, patchify_video_qwen25vl
from .dsva_adapter import DSVAConfig
from .dsva_qwen_vl import FORENSIC_PAD_TOKEN, CONTEXT_PAD_TOKEN, Qwen25VLWithDSVA, register_dsva_special_tokens
from .eval_dsva import evaluate_dsva_loop
from .leak_filter import filter_record_evidence, format_evidence_passages
from .overlay_mask import (
    OCRBox,
    classify_screen_locked_boxes,
    compute_subtubelet_pixel_residuals,
    masks_to_tubelet_grid,
    parse_record_ocr_boxes,
    rasterize_overlay_masks,
)
from .teacher_distill import export_distillation_manifest
from .train_dsva import DSVATrainConfig, train_dsva_loop


class SimpleOfflineTokenizer:
    """Tiny deterministic ASCII word/char tokenizer for zero-download unit tests."""

    def __init__(self, vocab_size: int = 500) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.additional_special_tokens: list[str] = []
        self._special_to_id: dict[str, int] = {}
        # Preset common JSON tokens in fixed IDs so decode works cleanly if needed
        self._next_special = vocab_size + 10

    def __len__(self) -> int:
        return max([self.vocab_size] + [v + 1 for v in self._special_to_id.values()])

    def add_special_tokens(self, spec: dict) -> int:
        added = 0
        for tok in spec.get('additional_special_tokens', []):
            if tok not in self.additional_special_tokens:
                self.additional_special_tokens.append(tok)
            if tok not in self._special_to_id:
                self._special_to_id[tok] = self._next_special
                self._next_special += 1
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special_to_id[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Map ASCII chars into [10 .. 265] cleanly inside vocab
        return [10 + (ord(ch) % 240) for ch in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        chars = []
        special_ids = set(self._special_to_id.values()) | {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        for tid in token_ids:
            if skip_special_tokens and tid in special_ids:
                continue
            if 10 <= tid < 250:
                chars.append(chr(tid - 10))
        return ''.join(chars)


def build_tiny_qwen25vl() -> tuple[Qwen2_5_VLForConditionalGeneration, SimpleOfflineTokenizer]:
    """Instantiate a 380K-parameter in-memory Qwen2_5_VLForConditionalGeneration (0 bytes downloaded)."""
    torch.manual_seed(7)
    cfg = Qwen2_5_VLConfig(
        vision_config={
            'depth': 2,
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_heads': 4,
            'in_channels': 3,
            'patch_size': 14,
            'spatial_merge_size': 2,
            'temporal_patch_size': 2,
            'window_size': 56,
            'out_hidden_size': 64,
            'fullatt_block_indexes': [1],
        },
        text_config={
            'vocab_size': 520,
            'hidden_size': 64,
            'intermediate_size': 128,
            'num_hidden_layers': 2,
            'num_attention_heads': 4,
            'num_key_value_heads': 2,
            'pad_token_id': 0,
            'bos_token_id': 1,
            'eos_token_id': 2,
            'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.0, 'mrope_section': [2, 3, 3]},
        },
        image_token_id=500,
        video_token_id=501,
        vision_start_token_id=502,
        vision_end_token_id=503,
    )
    base_model = Qwen2_5_VLForConditionalGeneration(cfg)
    tokenizer = SimpleOfflineTokenizer(vocab_size=504)
    return base_model, tokenizer


class LearningPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _write_synthetic_frames(self, folder: Path, count: int = 4, color: tuple[int, int, int] = (40, 120, 200)) -> list[dict]:
        folder.mkdir(parents=True, exist_ok=True)
        entries = []
        for i in range(count):
            arr = np.full((56, 56, 3), color, dtype=np.uint8)
            arr[:, (i * 8) % 48 : ((i * 8) % 48) + 8, :] = 240
            img_path = folder / f'frame_{i + 1:02d}.png'
            Image.fromarray(arr).save(img_path)
            entries.append({'reference': f'frame{i + 1}', 'path': str(img_path), 'time_seconds': float(i)})
        return entries

    def test_dataset_loaders_temporal_split_and_ravm_star_dedup(self) -> None:
        vids = self.root / 'videos'
        vids.mkdir()
        fakett_data = [
            {'video_id': f'tt_{i:02d}', 'description': f'Claim number {i}', 'annotation': 'fake' if i % 2 else 'real',
             'event': f'ev_{i}', 'publish_time': 1700000000 + i * 86400}
            for i in range(10)
        ]
        fakett_json = self.root / 'fakett.json'
        fakett_json.write_text(json.dumps(fakett_data), encoding='utf-8')
        tt_records = load_fakett(fakett_json, vids)
        self.assertEqual(len(tt_records), 10)
        for rec in tt_records:
            pub = model_input(rec)
            self.assertNotIn('expected_verdict', pub)
            self.assertNotIn('event_group_id', pub)

        splits = temporal_split(tt_records)
        self.assertEqual(len(splits['train']), 7)
        self.assertEqual(len(splits['val']), 2)
        self.assertEqual(len(splits['test']), 1)
        self.assertLess(splits['train'][-1]['publish_timestamp'], splits['val'][0]['publish_timestamp'])

        tt_manifest = self.root / 'fakett_manifest.jsonl'
        write_rows(tt_manifest, tt_records)

        # RAVM with 1 imported FakeTT row, 1 duplicate-claim row, and 2 clean RAVM* rows
        ravm_data = [
            {'sample_id': 'r1', 'claim': 'Imported row', 'veracity': 'fake', 'source_dataset': 'FakeTT',
             'attribution': ['claim']},
            {'sample_id': 'r2', 'claim': 'Claim number 1', 'veracity': 'fake', 'source_dataset': 'VOA',
             'attribution': ['claim']},
            {'sample_id': 'r3', 'claim': 'AI video clone of anchor', 'veracity': 'fake', 'source_dataset': 'BBC',
             'attribution': ['video', 'audio']},
            {'sample_id': 'r4', 'claim': 'Authentic broadcast report', 'veracity': 'real', 'source_dataset': 'AP',
             'attribution': []},
        ]
        ravm_json = self.root / 'ravm.json'
        ravm_json.write_text(json.dumps(ravm_data), encoding='utf-8')
        ravm_records = load_ravm(ravm_json, vids, exclude_imported=True, deduplicate_manifests=[tt_manifest])
        self.assertEqual([r['sample_id'] for r in ravm_records], ['ravm-r3', 'ravm-r4'])
        self.assertEqual(ravm_records[0]['mechanism_targets'], [0, 1, 0])
        self.assertFalse(ravm_records[0]['authentic_pixels'])
        self.assertEqual(ravm_records[1]['mechanism_targets'], [0, 0, 0])
        self.assertIsNone(ravm_records[1]['authentic_pixels'])

        # GroundLie360 6-type loader + temporal spans + CLI roundtrip
        gl_data = [
            {'video_id': 'gl1', 'title': 'CGI UFO over city', 'veracity': 'fake',
             'fake_types': ['cgi', 'false_title'], 'temporal_spans': [[1.5, 4.2]]},
        ]
        gl_json = self.root / 'gl.json'
        gl_json.write_text(json.dumps(gl_data), encoding='utf-8')
        gl_out = self.root / 'gl_out.jsonl'
        video_cli.main(['import-groundlie360', '--annotations', str(gl_json), '--video-root', str(vids), '--output', str(gl_out)])
        gl_records = read_rows(gl_out)
        self.assertEqual(gl_records[0]['mechanism_targets'], [1, 1, 0])
        self.assertFalse(gl_records[0]['authentic_pixels'])
        self.assertEqual(gl_records[0]['temporal_spans'], [[1.5, 4.2]])

    def test_leak_filter_blocks_factcheck_domains_and_posthoc_articles(self) -> None:
        # Video published 2024-05-10 UTC (1715299200)
        rec = {
            'sample_id': 'tt-1',
            'publish_timestamp': 1715299200.0,
            'claim': 'Bridge collapsed in storm',
            'expected_verdict': 'fake',
            'frozen_search': {
                'observation': {
                    'sources': [
                        {'reference': 's1', 'link': 'https://www.snopes.com/fact-check/bridge/', 'page_date': '2024-05-01',
                         'passages': [{'reference': 'p1', 'text': 'Rated False by Snopes'}]},
                        {'reference': 's2', 'link': 'https://www.bbc.com/news/world-123', 'page_date': '2024-05-25',
                         'passages': [{'reference': 'p2', 'text': 'Post-hoc debunk published two weeks later'}]},
                        {'reference': 's3', 'link': 'https://www.apnews.com/article/bridge-2019', 'page_date': '2019-11-03',
                         'passages': [{'reference': 'p3', 'text': 'Archival 2019 bridge maintenance footage'}]},
                    ]
                }
            },
        }
        cleaned, stats = filter_record_evidence(rec)
        self.assertEqual(stats['dropped_domain'], 1)
        self.assertEqual(stats['dropped_temporal'], 1)
        self.assertEqual(stats['kept'], 1)
        formatted = format_evidence_passages(cleaned)
        self.assertIn('Archival 2019 bridge maintenance footage', formatted)
        self.assertNotIn('Snopes', formatted)
        self.assertNotIn('Post-hoc debunk', formatted)

    def test_overlay_mask_separates_screen_locked_banner_from_moving_scene_text(self) -> None:
        # 4 frames: top banner stays fixed at [0.1, 0.05, 0.9, 0.22] (CAC),
        # while moving train logo shifts x across frames (OSF)
        boxes_json = []
        for t in range(4):
            boxes_json.append({'frame_index': t, 'x1': 0.10, 'y1': 0.05, 'x2': 0.90, 'y2': 0.22, 'text': 'BREAKING FAKE CAPTION'})
            boxes_json.append({'frame_index': t, 'x1': 0.05 + 0.22 * t, 'y1': 0.60, 'x2': 0.22 + 0.22 * t, 'y2': 0.78, 'text': 'METRO LINE 4'})
        record = {'ocr': {'boxes': boxes_json}}
        per_frame, preserved_text = parse_record_ocr_boxes(record, num_frames=4)
        # Both strings must stay available in the source-neutral text channel
        self.assertIn('BREAKING FAKE CAPTION', preserved_text)
        self.assertIn('METRO LINE 4', preserved_text)

        locked, _ = classify_screen_locked_boxes(per_frame, iou_threshold=0.75, min_persistent_frames=3)
        for t in range(4):
            self.assertEqual(len(locked[t]), 1)
            self.assertEqual(locked[t][0].text, 'BREAKING FAKE CAPTION')

        frame_masks = rasterize_overlay_masks(locked, num_frames=4, grid_h=8, grid_w=8)
        tubelet_mask = masks_to_tubelet_grid(frame_masks, t_grid=2, h_merged=8, w_merged=8).view(2, 8, 8)
        # Top banner rows masked (1.0), bottom moving-train rows unmasked (0.0)
        self.assertEqual(float(tubelet_mask[:, 0:2, 2:6].max().item()), 1.0)
        self.assertEqual(float(tubelet_mask[:, 5:7, :].max().item()), 0.0)

        # Sub-tubelet pixel residuals spike when frame 1 has abrupt splice vs smooth static video
        smooth = np.full((4, 56, 56, 3), 100, dtype=np.uint8)
        spliced = smooth.copy()
        spliced[1] = 250
        res_smooth = compute_subtubelet_pixel_residuals(smooth, t_grid=2, h_merged=2, w_merged=2)
        res_spliced = compute_subtubelet_pixel_residuals(spliced, t_grid=2, h_merged=2, w_merged=2)
        self.assertEqual(float(res_smooth.abs().max().item()), 0.0)
        self.assertGreater(float(res_spliced[0, :, 0].mean().item()), 0.5)

    def test_teacher_distillation_rejection_filtering_and_cli(self) -> None:
        manifest_rows = [
            {'sample_id': 'fakevv-1', 'dataset': 'fakevv', 'claim': 'Swapped entity', 'expected_verdict': 'fake'},
            {'sample_id': 'fakett-2', 'dataset': 'fakett', 'claim': 'Wrong teacher verdict', 'expected_verdict': 'real'},
        ]
        teacher_rows = [
            {'sample_id': 'fakevv-1', 'decision': {'verdict': 'fake', 'reason': 'Title entity conflicts with news broadcast.'},
             'route': {'selected_skills': ['Check_textual_factuality', 'Check_cross_modal_consistency']}},
            {'sample_id': 'fakett-2', 'decision': {'verdict': 'fake', 'reason': 'False alarm by teacher.'},
             'route': {'selected_skills': ['Check_visual_manipulation']}},
        ]
        m_path = self.root / 'in.jsonl'
        t_path = self.root / 'teacher.jsonl'
        out_path = self.root / 'distill.jsonl'
        write_rows(m_path, manifest_rows)
        write_rows(t_path, teacher_rows)

        rc = learning_cli.main([
            'export-distill',
            '--manifest', str(m_path),
            '--teacher-jsonl', str(t_path),
            '--output', str(out_path),
        ])
        self.assertEqual(rc, 0)
        exported = read_rows(out_path)
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported[0]['teacher_source'], 'verdict_or_annotation')
        self.assertEqual(exported[0]['mechanism_targets'], [None, 0, 1])
        self.assertIsNone(exported[0]['authentic_pixels'])
        # Rejected teacher trace falls back cleanly to ground-truth real supervision
        self.assertEqual(exported[1]['teacher_source'], 'verdict_or_annotation')
        self.assertEqual(exported[1]['mechanism_targets'], [0, 0, 0])

        strict_summary = export_distillation_manifest(
            manifest_rows, self.root / 'strict.jsonl', teacher_jsonl=t_path, require_teacher_match=True
        )
        self.assertEqual(strict_summary['exported_examples'], 1)

    def test_qwen25vl_dsva_forward_backward_gradients_and_stream_b_masking(self) -> None:
        base_model, tokenizer = build_tiny_qwen25vl()
        for_id, ctx_id = register_dsva_special_tokens(tokenizer, base_model)
        dsva_cfg = DSVAConfig(
            adapter_dim=32,
            num_forensic_queries=4,
            num_context_queries=4,
            num_layers=1,
            num_heads=4,
            dropout=0.0, context_encoding='feature-mask',
        )
        wrapper = Qwen25VLWithDSVA(
            base_model=base_model,
            dsva_config=dsva_cfg,
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            lora_rank=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
        )

        # Verify parameter freeze contract
        summary = wrapper.parameter_summary()
        self.assertGreater(summary['trainable_by_group']['dsva'], 0)
        self.assertGreater(summary['trainable_by_group']['lora'], 0)
        self.assertGreater(summary['trainable_by_group']['attrib_head'], 0)
        self.assertEqual(summary['trainable_by_group']['embeddings'], 0)
        self.assertEqual(summary['trainable_by_group']['other_trainable'], 0)

        # Build a 2-sample batch (4 frames of 56x56 -> T_grid=2, H_g=4, W_g=4, merged N_p=4 -> 8 video tokens)
        frames = np.random.RandomState(0).randint(0, 255, size=(4, 56, 56, 3), dtype=np.uint8)
        pvv, thw = patchify_video_qwen25vl(frames)
        pix_res = compute_subtubelet_pixel_residuals(frames, t_grid=2, h_merged=2, w_merged=2)
        ovl_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        collator = DSVACollator(
            tokenizer=tokenizer,
            video_token_id=int(base_model.config.video_token_id),
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            vision_start_token_id=int(base_model.config.vision_start_token_id),
            vision_end_token_id=int(base_model.config.vision_end_token_id),
            num_forensic_queries=4,
            num_context_queries=4,
            include_labels=True,
        )
        sample_a = {
            'sample_id': 's1', 'dataset': 'ravm', 'expected_verdict': 'fake',
            'verdict_target': 1.0, 'mechanism_targets': [1.0, 0.0, 1.0], 'authentic_pixels': True,
            'temporal_mask': None, 'temporal_spans': [], 'duration_seconds': 4.0, 'second_per_grid_t': 2.0,
            'pixel_values_video': pvv, 'video_grid_thw': thw, 'pixel_residuals': pix_res, 'overlay_mask': ovl_mask,
            'text_body': 'Claim: test claim.\nVerification JSON:\n',
            'target_text': '{"active_mechanisms":["textual","cross_modal"],"key_timestamps":[],"findings":"conflict","verdict":"fake"}',
        }
        sample_b = {
            **sample_a,
            'sample_id': 's2', 'expected_verdict': 'fake',
            'mechanism_targets': [0.0, 1.0, 0.0], 'authentic_pixels': False,
            'temporal_mask': torch.tensor([0.0, 1.0], dtype=torch.float32),
        }
        batch = collator([sample_a, sample_b])

        out = wrapper(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            pixel_values_videos=batch['pixel_values_videos'],
            video_grid_thw=batch['video_grid_thw'],
            second_per_grid_ts=batch['second_per_grid_ts'],
            mm_token_type_ids=batch['mm_token_type_ids'],
            pixel_residuals=batch['pixel_residuals'],
            overlay_masks=batch['overlay_masks'],
            labels=batch['labels'],
            prompt_last_indices=batch['prompt_last_indices'],
            verdict_targets=batch['verdict_targets'],
            mechanism_targets=batch['mechanism_targets'],
            authentic_pixels=batch['authentic_pixels'],
            temporal_masks=batch['temporal_masks'],
        )
        self.assertIsNotNone(out.loss)
        self.assertEqual(tuple(out.attrib_logits.shape), (2, 3))
        out.loss.backward()

        # Frozen ViT and frozen base LLM weights must receive NO gradients
        self.assertIsNone(wrapper.base_model.model.visual.patch_embed.proj.weight.grad)
        for name, param in wrapper.named_parameters():
            if not param.requires_grad:
                self.assertIsNone(param.grad, f'Frozen parameter {name} unexpectedly received grad')

        # Trainable DSVA streams, time heads, post-LLM attribution head, and LoRA must all receive gradients
        self.assertGreater(float(wrapper.dsva.forensic_in_proj[0].weight.grad.norm().item()), 0.0)
        self.assertGreater(float(wrapper.dsva.context_in_proj[0].weight.grad.norm().item()), 0.0)
        self.assertGreater(float(wrapper.dsva.forensic_time_head[0].weight.grad.norm().item()), 0.0)
        self.assertGreater(float(wrapper.attrib_head[1].weight.grad.norm().item()), 0.0)
        lora_b_grads = [
            float(p.grad.norm().item())
            for n, p in wrapper.named_parameters()
            if 'lora_B' in n and p.grad is not None
        ]
        self.assertTrue(any(g > 0.0 for g in lora_b_grads))

        # Verify Stream B cross-attention blocks screen-locked banner patches (indices 0, 1 masked with 1.0)
        wrapper.eval()
        feats_1 = torch.randn(2, 4, 64)
        feats_2 = feats_1.clone()
        feats_2[:, 0:2, :] += 50.0  # Massive perturbation purely inside masked banner region
        out_1 = wrapper.dsva(feats_1, overlay_mask=ovl_mask)
        out_2 = wrapper.dsva(feats_2, overlay_mask=ovl_mask)
        diff = float((out_1.context_llm_tokens - out_2.context_llm_tokens).abs().max().item())
        self.assertLess(diff, 1e-3)

    def test_end_to_end_splice_augmentation_mini_train_checkpoint_and_eval(self) -> None:
        frames_a = self._write_synthetic_frames(self.root / 'frames_a', count=4, color=(30, 90, 180))
        frames_b = self._write_synthetic_frames(self.root / 'frames_b', count=4, color=(200, 60, 40))

        records = [
            {
                'sample_id': 'real-1',
                'dataset': 'fakett',
                'source_video_id': 'vid_a',
                'claim': 'Authentic clip A',
                'expected_verdict': 'real',
                'frames': frames_a,
                'duration_seconds': 4.0,
                'transcript': {'text': 'Normal report'},
                'ocr': 'LIVE',
                'evidence': [{'reference': 'ev1', 'text': 'Confirmed report', 'url': 'https://bbc.com/news/1'}],
            },
            {
                'sample_id': 'fake-2',
                'dataset': 'groundlie360',
                'source_video_id': 'vid_b',
                'claim': 'Manipulated clip B',
                'expected_verdict': 'fake',
                'mechanism_targets': [0, 1, 0],
                'authentic_pixels': False,
                'temporal_spans': [[2.0, 4.0]],
                'frames': frames_b,
                'duration_seconds': 4.0,
                'transcript': None,
                'ocr': None,
                'evidence': [],
            },
        ]
        manifest_path = self.root / 'mini.jsonl'
        write_rows(manifest_path, records)

        # Auxiliary splice targets must preserve the verification verdict and rationale.
        aug_ds = DSVAVideoDataset(
            manifest_path,
            num_frames=4,
            target_hw=(56, 56),
            is_train=True,
            splice_prob=1.0,
            use_cv_overlay_fallback=False,
        )
        aug_item = aug_ds[0]
        self.assertEqual(aug_item['expected_verdict'], 'real')
        self.assertEqual(aug_item['mechanism_targets'], [0.0, 0.0, 0.0])
        self.assertIsNone(aug_item['authentic_pixels'])
        self.assertGreater(float(aug_item['auxiliary_temporal_mask'].sum()), 0.0)

        # Run 2-step offline training loop + checkpoint save/reload + evaluation
        base_model, tokenizer = build_tiny_qwen25vl()
        for_id, ctx_id = register_dsva_special_tokens(tokenizer, base_model)
        dsva_cfg = DSVAConfig(
            adapter_dim=32,
            num_forensic_queries=4,
            num_context_queries=4,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
        )
        model = Qwen25VLWithDSVA(
            base_model=base_model,
            dsva_config=dsva_cfg,
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            lora_rank=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
        )

        train_ds = DSVAVideoDataset(manifest_path, num_frames=4, target_hw=(56, 56), is_train=True, splice_prob=0.5)
        eval_records = [dict(records[0], sample_id='heldout', source_video_id='heldout-video',
                             frames=self._write_synthetic_frames(self.root / 'heldout', count=4, color=(15, 45, 70)))]
        eval_ds = DSVAVideoDataset(eval_records, num_frames=4, target_hw=(56, 56), is_train=False)
        ckpt_dir = self.root / 'ckpt'
        t_cfg = DSVATrainConfig(
            output_dir=str(ckpt_dir),
            num_frames=4,
            image_size=56,
            adapter_dim=32,
            num_forensic_queries=4,
            num_context_queries=4,
            num_adapter_layers=1,
            num_adapter_heads=4,
            lora_rank=4,
            batch_size=1,
            grad_accum_steps=1,
            epochs=1,
            max_steps=2,
            precision='fp32',
            log_every=1,
            eval_every=2,
        )
        train_summary = train_dsva_loop(model, tokenizer, train_ds, eval_ds, t_cfg)
        self.assertEqual(train_summary['completed_steps'], 2)
        self.assertTrue((ckpt_dir / 'final' / 'adapter_weights.pt').is_file())
        self.assertTrue((ckpt_dir / 'best' / 'dsva_config.json').is_file())

        # Reload saved adapter into a fresh tiny model and verify bit-identical outputs
        fresh_base, _ = build_tiny_qwen25vl()
        register_dsva_special_tokens(tokenizer, fresh_base)
        reloaded = Qwen25VLWithDSVA(
            base_model=fresh_base,
            dsva_config=dsva_cfg,
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            lora_rank=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
        )
        reloaded.load_adapter(ckpt_dir / 'final')

        collator = DSVACollator(
            tokenizer=tokenizer,
            video_token_id=int(base_model.config.video_token_id),
            forensic_token_id=for_id,
            context_token_id=ctx_id,
            vision_start_token_id=int(base_model.config.vision_start_token_id),
            vision_end_token_id=int(base_model.config.vision_end_token_id),
            num_forensic_queries=4,
            num_context_queries=4,
            include_labels=False,
        )
        test_batch = collator([eval_ds[0]])
        model.eval()
        reloaded.eval()
        with torch.no_grad():
            o1 = model(
                input_ids=test_batch['input_ids'],
                attention_mask=test_batch['attention_mask'],
                pixel_values_videos=test_batch['pixel_values_videos'],
                video_grid_thw=test_batch['video_grid_thw'],
                mm_token_type_ids=test_batch['mm_token_type_ids'],
                pixel_residuals=test_batch['pixel_residuals'],
                overlay_masks=test_batch['overlay_masks'],
            )
            o2 = reloaded(
                input_ids=test_batch['input_ids'],
                attention_mask=test_batch['attention_mask'],
                pixel_values_videos=test_batch['pixel_values_videos'],
                video_grid_thw=test_batch['video_grid_thw'],
                mm_token_type_ids=test_batch['mm_token_type_ids'],
                pixel_residuals=test_batch['pixel_residuals'],
                overlay_masks=test_batch['overlay_masks'],
            )
        self.assertLess(float((o1.attrib_logits - o2.attrib_logits).abs().max().item()), 1e-6)

        # Run full evaluation loop (generates predictions.jsonl + predictions.summary.json)
        pred_jsonl = self.root / 'predictions.jsonl'
        eval_summary = evaluate_dsva_loop(
            reloaded,
            tokenizer,
            eval_ds,
            output_jsonl=pred_jsonl,
            batch_size=1,
            max_new_tokens=12,
        )
        self.assertEqual(eval_summary['examples'], 1)
        self.assertIn('real', eval_summary)
        self.assertIn('attribution', eval_summary)
        self.assertIn('authentic_pixel_invariance', eval_summary)
        self.assertNotIn('temporal_grounding', eval_summary)  # Cached times do not establish adjacent raw windows.
        self.assertTrue(pred_jsonl.is_file())
        self.assertTrue(pred_jsonl.with_suffix('.summary.json').is_file())

    def test_chatml_wrapping_and_unequal_length_batched_generation_parity(self) -> None:
        base_model, tokenizer = build_tiny_qwen25vl()
        tokenizer.add_special_tokens({'additional_special_tokens': ['<|im_start|>', '<|im_end|>']})
        tokenizer.get_vocab = lambda: dict(tokenizer._special_to_id)
        for_id, ctx_id = register_dsva_special_tokens(tokenizer, base_model)

        dsva_cfg = DSVAConfig(
            adapter_dim=32,
            num_forensic_queries=4,
            num_context_queries=4,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
        )
        wrapper = Qwen25VLWithDSVA(
            base_model=base_model,
            dsva_config=dsva_cfg,
            forensic_token_id=for_id,
            context_token_id=ctx_id,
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
            num_forensic_queries=4,
            num_context_queries=4,
            include_labels=False,
        )
        self.assertTrue(collator.use_chatml)

        rng = np.random.RandomState(42)
        f1 = rng.randint(0, 255, size=(4, 56, 56, 3), dtype=np.uint8)
        f2 = rng.randint(0, 255, size=(4, 56, 56, 3), dtype=np.uint8)
        pvv1, thw1 = patchify_video_qwen25vl(f1)
        pvv2, thw2 = patchify_video_qwen25vl(f2)
        item_short = {
            'sample_id': 'short', 'dataset': 'fakett', 'expected_verdict': 'real',
            'verdict_target': 0.0, 'mechanism_targets': [0.0, 0.0, 0.0], 'authentic_pixels': True,
            'temporal_mask': None, 'temporal_spans': [], 'duration_seconds': 4.0, 'second_per_grid_t': 2.0,
            'pixel_values_video': pvv1, 'video_grid_thw': thw1, 'pixel_residuals': None, 'overlay_mask': None,
            'text_body': 'Short prompt.', 'target_text': '{}',
        }
        item_long = {
            **item_short,
            'sample_id': 'long',
            'pixel_values_video': pvv2, 'video_grid_thw': thw2,
            'text_body': 'Much longer verification prompt with external evidence passages and transcript text!',
        }

        batched_out = wrapper.generate_structured(collator([item_short, item_long]), tokenizer=tokenizer, max_new_tokens=6)
        single_0 = wrapper.generate_structured(collator([item_short]), tokenizer=tokenizer, max_new_tokens=6)[0]
        single_1 = wrapper.generate_structured(collator([item_long]), tokenizer=tokenizer, max_new_tokens=6)[0]

        for key in ('textual', 'visual_forensic', 'cross_modal'):
            self.assertAlmostEqual(batched_out[0]['attribution_probs'][key], single_0['attribution_probs'][key], places=3)
            self.assertAlmostEqual(batched_out[1]['attribution_probs'][key], single_1['attribution_probs'][key], places=3)
        self.assertEqual(batched_out[0]['raw_generation'], single_0['raw_generation'])
        self.assertEqual(batched_out[1]['raw_generation'], single_1['raw_generation'])

    def test_raw_video_file_decoding_when_frames_not_preextracted(self) -> None:
        import cv2

        avi_path = self.root / 'synthetic.avi'
        writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*'MJPG'), 4.0, (56, 56))
        for i in range(6):
            frame = np.full((56, 56, 3), 30 + i * 25, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        manifest = self.root / 'raw_vid.jsonl'
        write_rows(manifest, [{
            'sample_id': 'raw-1',
            'dataset': 'ravm',
            'source_video_id': 'synthetic',
            'claim': 'Raw video test',
            'expected_verdict': 'real',
            'frames': [],
            'video_path': str(avi_path),
            'transcript': None,
            'ocr': None,
            'evidence': [],
        }])
        ds = DSVAVideoDataset(manifest, num_frames=4, target_hw=(56, 56), is_train=False)
        item = ds[0]
        self.assertEqual(item['video_grid_thw'].tolist(), [2, 4, 4])
        self.assertEqual(tuple(item['pixel_residuals'].shape), (2, 4, 4))
        self.assertEqual(tuple(item['overlay_mask'].shape), (2, 4))


if __name__ == '__main__':
    unittest.main()
