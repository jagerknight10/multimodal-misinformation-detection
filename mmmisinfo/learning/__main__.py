"""CLI entrypoint for DSVA teacher distillation export, training, and single-pass evaluation."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from collections import Counter

from ..video.data import read_rows, write_json, write_rows
from .eval_dsva import run_evaluation_from_checkpoint
from .teacher_distill import export_distillation_manifest, calibrate_teacher_reliability
from .leak_filter import filter_record_evidence
from .audit import audit_splits, fingerprint_media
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
    train.add_argument('--splice-prob', type=float, default=0.0, help='Auxiliary splice localization only; never changes verdicts')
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
    train.add_argument('--no-gradient-checkpointing', action='store_true')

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
            splice_prob=args.splice_prob,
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
            gradient_checkpointing=not args.no_gradient_checkpointing, lora_only=args.lora_only,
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
        )
    else:
        raise ValueError(f'Unknown command: {args.command}')

    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
