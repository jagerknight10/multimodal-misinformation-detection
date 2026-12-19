"""CLI entrypoint for DSVA teacher distillation export, training, and single-pass evaluation."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from collections import Counter

from ..video.data import read_rows, write_json, write_rows
from .audit import audit_splits, fingerprint_media
from .banner_detector import (
    BannerClassifier,
    compute_ocr_box_features,
    extract_native_ocr_boxes,
    make_banner_evaluation_pairs,
    render_synthetic_banner_on_frames,
    synthetic_word_boxes,
    train_banner_classifier_from_samples,
)
from .dataset import sample_record_video
from .eval_dsva import run_evaluation_from_checkpoint
from .leak_filter import filter_record_evidence
from .overlay_mask import OCRBox
from .teacher_distill import calibrate_teacher_reliability, export_distillation_manifest
from .temporal_selector import extract_and_cache_video_scan, make_qwen_vit_frame_encoder
from .train_dsva import DSVATrainConfig, run_training_from_manifests


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python3 -m mmmisinfo.learning',
        description='DSVA + Qwen2.5-VL structured video misinformation learning pipeline',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # 1. export-distill
    distill = sub.add_parser(
        'export-distill',
        help='Export rejection-filtered 32B v2 teacher traces + 3-way mechanism targets into JSONL',
    )
    distill.add_argument('--manifest', required=True, help='Prepared input video manifest JSONL')
    distill.add_argument('--output', required=True, help='Output distillation training JSONL')
    distill.add_argument('--calibration', help='Reliability calibration JSON from human training audits')
    distill.add_argument('--teacher-audit', help='Per-example human grounding reviews JSONL')
    distill.add_argument('--teacher-jsonl', help='Optional 32B v2 routed predictions JSONL')
    distill.add_argument(
        '--require-teacher-match',
        action='store_true',
        help='Keep only examples where the 32B v2 teacher matched expected_verdict',
    )

    filtered = sub.add_parser('filter-evidence', help='Filter one snapshot before teacher and student use')
    filtered.add_argument('--manifest', required=True)
    filtered.add_argument('--output', required=True)
    calibrated = sub.add_parser('calibrate-teacher', help='Calibrate task reliability from human training audits')
    calibrated.add_argument('--audits', required=True)
    calibrated.add_argument('--output', required=True)
    fingerprint = sub.add_parser('fingerprint-media', help='Compute raw-video hashes for duplicate review')
    fingerprint.add_argument('--manifest', required=True)
    fingerprint.add_argument('--output', required=True)
    check = sub.add_parser('preflight', help='Audit split overlap, supervision, and local media before training')
    check.add_argument('--train-manifest', required=True)
    check.add_argument('--val-manifest')
    check.add_argument('--test-manifest')
    check.add_argument('--allow-event-overlap', action='store_true')
    check.add_argument('--output', required=True)

    # 1b. merge-manifests
    merge = sub.add_parser(
        'merge-manifests',
        help='Merge manifests; only identical duplicate sample IDs are removed',
    )
    merge.add_argument('--manifest', action='append', required=True, help='Input manifest JSONL (repeat per dataset)')
    merge.add_argument('--output', required=True, help='Combined output manifest JSONL')
    merge.add_argument('--seed', type=int, default=42, help='Deterministic shuffle seed')

    # 1c. train-banner-clf
    bclf = sub.add_parser(
        'train-banner-clf',
        help='Train lightweight BannerClassifier from exact synthetic banner boxes (+ optional audited real boxes)',
    )
    bclf.add_argument('--manifest', required=True, help='Training video manifest JSONL')
    bclf.add_argument('--output', required=True, help='Output banner_clf.pt checkpoint path')
    bclf.add_argument('--max-videos', type=int, default=300)
    bclf.add_argument('--num-frames', type=int, default=16)
    bclf.add_argument('--audited-boxes', help='Optional JSONL of human-audited real OCR boxes with is_banner (0/1)')
    bclf.add_argument('--seed', type=int, default=42)
    bclf.add_argument('--ocr-backend', choices=('paddleocr', 'easyocr'), default='easyocr')

    # 1d. scan-videos
    scan = sub.add_parser(
        'scan-videos',
        help='Extract native-res OCR boxes + banner-free 1 fps fp16 scan caches (<= 300 frames/video)',
    )
    scan.add_argument('--manifest', required=True, help='Input manifest JSONL with video_path')
    scan.add_argument('--output', required=True, help='Output manifest JSONL with scan_cache_path attached')
    scan.add_argument('--cache-dir', required=True, help='Directory to store compact .pt scan caches')
    scan.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct', help='Base Qwen2.5-VL model for frozen ViT scan')
    scan.add_argument('--model-revision', help='Optional Hugging Face commit pin')
    scan.add_argument('--banner-classifier', help='Optional trained banner_clf.pt checkpoint')
    scan.add_argument('--ocr-backend', choices=('auto', 'paddleocr', 'easyocr', 'none'), default='easyocr')
    scan.add_argument('--scan-fps', type=float, default=1.0)
    scan.add_argument('--max-scan-frames', type=int, default=300)
    scan.add_argument('--image-size', type=int, default=224)
    scan.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'), default='bf16')

    pairs = sub.add_parser('make-banner-pairs', help='Cluster-only paired evaluation rendering with a neutral-occlusion control')
    pairs.add_argument('--manifest', required=True)
    pairs.add_argument('--output', required=True, help='Output manifest for all three conditions')
    pairs.add_argument('--video-dir', required=True)
    pairs.add_argument('--banner-text', help='Default conflicting banner. Otherwise set evaluation_banner_text per row.')
    pairs.add_argument('--seed', type=int, default=42)

    # 2. train
    train = sub.add_parser('train', help='Train DSVA + LoRA + post-LLM attribution on Qwen2.5-VL')
    train.add_argument('--train-manifest', required=True, help='Training JSONL manifest')
    train.add_argument('--val-manifest', help='Optional validation JSONL manifest')
    train.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct', help='Base Qwen2.5-VL model ID or path')
    train.add_argument('--model-revision', help='Pin the base model to a Hugging Face commit')
    train.add_argument('--output-dir', required=True, help='Output checkpoint directory')
    train.add_argument('--num-frames', type=int, default=16)
    train.add_argument('--image-size', type=int, default=224)
    train.add_argument('--adapter-dim', type=int, default=512)
    train.add_argument('--num-forensic-queries', type=int, default=16)
    train.add_argument('--num-context-queries', type=int, default=16)
    train.add_argument('--num-adapter-layers', type=int, default=2)
    train.add_argument('--num-adapter-heads', type=int, default=8)
    train.add_argument('--lora-rank', type=int, default=16)
    train.add_argument('--lora-alpha', type=float, default=32.0)
    train.add_argument('--lora-dropout', type=float, default=0.05)
    train.add_argument('--lambda-attrib', type=float, default=0.5)
    train.add_argument('--lambda-orth', type=float, default=0.0)
    train.add_argument('--lambda-temp', type=float, default=0.3)
    train.add_argument('--lambda-visual-evidence', type=float, default=0.5)
    train.add_argument('--lambda-banner-inv', '--lambda-occlusion-stability', dest='lambda_banner_inv', type=float, default=0.0,
                       help='Optional consistency under an extra grey occlusion. This is not banner-text supervision.')
    train.add_argument('--splice-prob', type=float, default=0.0, help='Auxiliary splice localization only; never changes verdicts')
    train.add_argument('--context-dropout-prob', type=float, default=0.0, help='Randomly drop audio+search during training so video branch learns')
    train.add_argument('--banner-aug-prob', type=float, default=0.0, help='Paired synthetic banner consistency prob during training')
    train.add_argument('--banner-classifier', help='Optional trained banner_clf.pt checkpoint')
    train.add_argument('--max-text-tokens', type=int, default=768)
    train.add_argument('--batch-size', type=int, default=1)
    train.add_argument('--grad-accum-steps', type=int, default=8)
    train.add_argument('--epochs', type=int, default=3)
    train.add_argument('--max-steps', type=int)
    train.add_argument('--adapter-lr', type=float, default=2e-4)
    train.add_argument('--lora-lr', type=float, default=1e-4)
    train.add_argument('--weight-decay', type=float, default=0.01)
    train.add_argument('--warmup-ratio', type=float, default=0.05)
    train.add_argument('--max-grad-norm', type=float, default=1.0)
    train.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'), default='bf16')
    train.add_argument('--log-every', type=int, default=10)
    train.add_argument('--eval-every', type=int, default=200)
    train.add_argument('--num-workers', type=int, default=0)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--lora-only', action='store_true', help='Control: ordinary video LoRA SFT without DSVA or auxiliary heads')
    train.add_argument('--resume-from')
    train.add_argument('--checkpoint-every', type=int, default=200)
    train.add_argument('--allow-event-overlap', action='store_true')
    train.add_argument('--context-encoding', choices=['pixel-mask', 'feature-mask'], default='pixel-mask')
    train.add_argument('--no-native-video-tokens', action='store_true')
    train.add_argument('--no-forensic-stream', action='store_true', help='Disable Stream A forensic bank on datasets without pixel-forgery labels')
    train.add_argument('--no-claim-conditioning', action='store_true', help='Ablation: disable claim-conditioned Stream B queries')
    train.add_argument('--use-temporal-selector', action='store_true', help='Enable claim-conditioned temporal selector over 1 fps scan caches')
    train.add_argument('--selector-dim', type=int, default=256)
    train.add_argument('--no-gradient-checkpointing', action='store_true')
    train.add_argument('--check-gradients', action='store_true', help='Cluster smoke check: require finite nonzero LoRA, DSVA and selection gradients')

    # 3. eval
    ev = sub.add_parser('eval', help='Run single-pass DSVA evaluation on a test manifest')
    ev.add_argument('--manifest', required=True, help='Test JSONL manifest')
    ev.add_argument('--checkpoint-dir', required=True, help='Directory containing adapter_weights.pt and dsva_config.json')
    ev.add_argument('--output', required=True, help='Output predictions JSONL path')
    ev.add_argument('--model', default=None, help='Base Qwen2.5-VL model ID or path')
    ev.add_argument('--num-frames', type=int)
    ev.add_argument('--image-size', type=int)
    ev.add_argument('--batch-size', type=int, default=1)
    ev.add_argument('--max-text-tokens', type=int)
    ev.add_argument('--max-new-tokens', type=int, default=160)
    ev.add_argument('--precision', choices=('bf16', 'fp16', 'fp32'), default='bf16')
    ev.add_argument('--banner-classifier', help='Optional trained banner_clf.pt checkpoint')

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'filter-evidence':
        records = read_rows(args.manifest)
        filtered = [filter_record_evidence(r)[0] for r in records]
        write_rows(args.output, filtered)
        summary = {'examples': len(filtered), 'output': args.output}
    elif args.command == 'calibrate-teacher':
        summary = calibrate_teacher_reliability(read_rows(args.audits))
        write_json(args.output, summary)
    elif args.command == 'fingerprint-media':
        records = fingerprint_media(read_rows(args.manifest))
        write_rows(args.output, records)
        summary = {'examples': len(records), 'output': args.output}
    elif args.command == 'preflight':
        splits = {name: read_rows(path) for name, path in (
            ('train', args.train_manifest), ('val', args.val_manifest), ('test', args.test_manifest)) if path}
        summary = audit_splits(splits, args.allow_event_overlap)
        from ..video.annotations import mechanism_supervision, visual_provenance
        summary['supervision'] = {name: {
            'known_mechanism_labels': sum(sum(w > 0 for w in mechanism_supervision(r)[1]) for r in records),
            'known_visual_labels': sum(visual_provenance(r) is not None for r in records),
            'grounded_explanations': sum(float(r.get('explanation_weight', 0)) > 0 or bool(r.get('verified_explanation')) for r in records),
            'raw_videos': sum(bool(r.get('video_path')) and Path(r['video_path']).is_file() for r in records),
            'retrospective_evidence': sum(filter_record_evidence(r)[0]['evidence_policy']['mode'] == 'retrospective' for r in records),
        } for name, records in splits.items()}
        write_json(args.output, summary)
    elif args.command == 'export-distill':
        summary = export_distillation_manifest(
            records=read_rows(args.manifest),
            output_path=args.output,
            teacher_jsonl=args.teacher_jsonl,
            require_teacher_match=args.require_teacher_match,
            calibration=json.loads(Path(args.calibration).read_text()) if args.calibration else None,
            teacher_audit=read_rows(args.teacher_audit) if args.teacher_audit else None,
        )
    elif args.command == 'merge-manifests':
        combined = []
        seen_ids: dict[str, dict] = {}
        for m_path in args.manifest:
            for row in read_rows(m_path):
                sid = row['sample_id']
                if sid in seen_ids:
                    if seen_ids[sid] != row:
                        raise ValueError(f'Conflicting duplicate sample ID: {sid}')
                    continue
                seen_ids[sid] = row
                combined.append(row)
        rng = random.Random(args.seed)
        rng.shuffle(combined)
        write_rows(args.output, combined)
        summary = {
            'total_examples': len(combined),
            'by_dataset': dict(Counter(r.get('dataset', 'unknown') for r in combined)),
            'by_verdict': dict(Counter(r['expected_verdict'] for r in combined)),
            'output': args.output,
        }
        write_json(f'{args.output}.merge_summary.json', summary)
    elif args.command == 'make-banner-pairs':
        rows = make_banner_evaluation_pairs(read_rows(args.manifest), args.video_dir, args.banner_text, args.seed)
        write_rows(args.output, rows)
        summary = {'examples': len(rows), 'source_videos': len(rows)//3, 'output': args.output}
    elif args.command == 'train-banner-clf':
        records = read_rows(args.manifest)[: args.max_videos]
        if not records or any(r.get('split') != 'train' for r in records):
            raise ValueError('train-banner-clf requires records explicitly assigned to the training split')
        box_feats, box_labels = [], []
        real_negatives = 0
        rng = random.Random(args.seed)
        for idx, rec in enumerate(records):
            try:
                sample = sample_record_video(rec, num_frames=args.num_frames, target_hw=(224, 224))
            except (FileNotFoundError, ValueError):
                continue
            aug_frames, syn_boxes = render_synthetic_banner_on_frames(
                sample.frames,
                banner_text=str(rec.get('claim') or 'Breaking news update'),
                seed=args.seed + idx,
            )
            # Real moving text boxes are conservative, weak scene-text negatives. Preserve
            # audited-box support for stationary signs without requiring a new dataset.
            raw = extract_native_ocr_boxes(rec['video_path'], sample.source_indices, sample.times,
                                           backend=args.ocr_backend)
            real_boxes = [[] for _ in range(len(sample.frames))]
            for b in raw:
                real_boxes[b['frame_index']].append(OCRBox(b['x1'], b['y1'], b['x2'], b['y2'], b['text'], b['frame_index']))
            real_features = compute_ocr_box_features(real_boxes, frames_rgb=sample.frames)
            negatives = []
            sizes = []
            for frame_boxes, features in zip(real_boxes, real_features):
                for box, feat in zip(frame_boxes, features):
                    if 0.01 < feat[6] < 0.12 and feat[7] == 0 and 0.15 < feat[5] < 0.85:
                        negatives.append(feat)
                        sizes.append((feat[2], feat[3]))
            real_negatives += len(negatives)
            box_feats.extend(negatives)
            box_labels.extend([0.0]*len(negatives))
            syn_boxes = synthetic_word_boxes(syn_boxes, seed=args.seed+idx, sizes=sizes)
            # Match synthetic positive/negative sizes. Width alone must not reveal the label.
            n_f = len(aug_frames)
            combined_boxes: list[list[OCRBox]] = [[] for _ in range(n_f)]
            combined_labels: list[list[float]] = [[] for _ in range(n_f)]
            dx = rng.uniform(0.04, 0.10) * rng.choice((-1.0, 1.0))
            base_x = rng.uniform(0.15, 0.55)
            base_y = rng.uniform(0.35, 0.72)
            neg_w = syn_boxes[0][0].x2-syn_boxes[0][0].x1
            neg_h = syn_boxes[0][0].y2-syn_boxes[0][0].y1
            for t in range(n_f):
                for b in syn_boxes[t]:
                    combined_boxes[t].append(b)
                    combined_labels[t].append(1.0)
                sx1 = min(max(base_x + dx * t, 0.02), 0.98-neg_w)
                combined_boxes[t].append(
                    OCRBox(x1=sx1, y1=base_y, x2=sx1 + neg_w, y2=min(base_y + neg_h, 0.96), text='SCENE', frame_index=t)
                )
                combined_labels[t].append(0.0)
            feats_nested = compute_ocr_box_features(combined_boxes, frames_rgb=aug_frames)
            for f_list, l_list in zip(feats_nested, combined_labels):
                box_feats.extend(f_list)
                box_labels.extend(l_list)
        if args.audited_boxes:
            for row in read_rows(args.audited_boxes):
                if row.get('split') != 'train':
                    raise ValueError('Audited banner boxes must come from training sources')
                if isinstance(row.get('features'), list) and row.get('is_banner') in (0, 1, True, False):
                    box_feats.append([float(v) for v in row['features']])
                    box_labels.append(float(bool(row['is_banner'])))
        summary = train_banner_classifier_from_samples(box_feats, box_labels, args.output, seed=args.seed)
        summary['real_scene_weak_negatives'] = real_negatives
    elif args.command == 'scan-videos':
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration

        records = read_rows(args.manifest)
        if not records:
            raise ValueError('Scan manifest is empty')
        dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.precision] if torch.cuda.is_available() else torch.float32
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model,
            dtype=dtype,
            revision=args.model_revision,
            device_map={'': 'cuda:0'} if torch.cuda.is_available() else None,
        )
        base_model.eval()
        vision_cfg = base_model.config.vision_config
        encode_fn = make_qwen_vit_frame_encoder(
            base_model, patch_size=int(vision_cfg.patch_size), merge_size=int(vision_cfg.spatial_merge_size)
        )
        b_clf = BannerClassifier.load(args.banner_classifier) if args.banner_classifier else None
        cache_root = Path(args.cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        updated, scanned, failed = [], 0, 0
        for rec in records:
            out_rec = dict(rec)
            v_path = rec.get('video_path')
            if v_path and Path(v_path).is_file():
                target_cache = cache_root / f"{rec['sample_id']}.scan.pt"
                try:
                    existing_boxes = rec['ocr'].get('boxes') if isinstance(rec.get('ocr'), dict) and rec['ocr'].get('boxes') else None
                    extract_and_cache_video_scan(
                        video_path=v_path,
                        cache_path=target_cache,
                        encode_frames_fn=encode_fn,
                        scan_fps=args.scan_fps,
                        max_scan_frames=args.max_scan_frames,
                        scan_hw=(args.image_size, args.image_size),
                        ocr_backend=args.ocr_backend,
                        existing_ocr_boxes=existing_boxes,
                        banner_classifier=b_clf,
                    )
                    out_rec['scan_cache_path'] = str(target_cache.resolve())
                    out_rec.pop('scan_error', None)
                    scanned += 1
                except Exception as error:
                    failed += 1
                    out_rec['scan_error'] = str(error)
                    out_rec.pop('scan_cache_path', None)
            else:
                failed += 1
                out_rec['scan_error'] = 'Source video is missing'
                out_rec.pop('scan_cache_path', None)
            updated.append(out_rec)
        write_rows(args.output, updated)
        summary = {'total_examples': len(records), 'scanned': scanned, 'failed': failed, 'output': args.output}
        if failed:
            write_json(f'{args.output}.scan_summary.json', summary)
            raise RuntimeError(f'{failed} scans failed. See scan_error in {args.output}. Repair and re-run scan-videos.')
    elif args.command == 'train':
        cfg = DSVATrainConfig(
            model_name_or_path=args.model, model_revision=args.model_revision,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            image_size=args.image_size,
            adapter_dim=args.adapter_dim,
            num_forensic_queries=args.num_forensic_queries,
            num_context_queries=args.num_context_queries,
            num_adapter_layers=args.num_adapter_layers,
            num_adapter_heads=args.num_adapter_heads,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lambda_attrib=args.lambda_attrib,
            lambda_orth=args.lambda_orth,
            lambda_temp=args.lambda_temp,
            lambda_visual_evidence=args.lambda_visual_evidence,
            lambda_banner_inv=args.lambda_banner_inv,
            splice_prob=args.splice_prob,
            context_dropout_prob=args.context_dropout_prob,
            banner_aug_prob=args.banner_aug_prob,
            banner_classifier_path=args.banner_classifier,
            max_text_tokens=args.max_text_tokens,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            epochs=args.epochs,
            max_steps=args.max_steps,
            adapter_lr=args.adapter_lr,
            lora_lr=args.lora_lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            precision=args.precision,
            log_every=args.log_every,
            eval_every=args.eval_every,
            num_workers=args.num_workers,
            seed=args.seed,
            resume_from=args.resume_from, checkpoint_every=args.checkpoint_every,
            allow_event_overlap=args.allow_event_overlap, context_encoding=args.context_encoding,
            include_native_video_tokens=not args.no_native_video_tokens,
            use_forensic_stream=not args.no_forensic_stream,
            use_claim_conditioning=not args.no_claim_conditioning,
            use_temporal_selector=args.use_temporal_selector,
            selector_dim=args.selector_dim,
            gradient_checkpointing=not args.no_gradient_checkpointing, lora_only=args.lora_only,
            check_gradients=args.check_gradients,
        )
        summary = run_training_from_manifests(args.train_manifest, args.val_manifest, cfg)
    elif args.command == 'eval':
        summary = run_evaluation_from_checkpoint(
            manifest_path=args.manifest,
            checkpoint_dir=args.checkpoint_dir,
            output_jsonl=args.output,
            model_name_or_path=args.model,
            num_frames=args.num_frames,
            image_size=args.image_size,
            batch_size=args.batch_size,
            max_text_tokens=args.max_text_tokens,
            max_new_tokens=args.max_new_tokens,
            precision=args.precision,
            banner_classifier_path=args.banner_classifier,
        )
    else:
        raise ValueError(f'Unknown command: {args.command}')

    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
