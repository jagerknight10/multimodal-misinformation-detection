"""Command-line entry points for the small M4FC pilot."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .data import OUTPUT_ROOT, _read_jsonl, prepare_additional_false, prepare_pilot
from .runner import run_condition, summarize


def _model_slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-") or "model"


def _parser():
    parser = argparse.ArgumentParser(
        prog="python3 -m mmmisinfo.benchmark.m4fc",
        description="Prepare and run a paired 50-sample M4FC verdict pilot.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="download images and freeze M4FC evidence")
    prepare.add_argument("--seed", type=int, default=20261116)
    prepare.add_argument("--evidence-sleep", type=float, default=1.0)

    extra = commands.add_parser(
        "prepare-extra-false",
        help="add 20 new false test items in a separate manifest",
    )
    extra.add_argument("--seed", type=int, default=20261117)
    extra.add_argument("--evidence-sleep", type=float, default=1.0)

    run = commands.add_parser("run", help="run one condition on SoCLaaS")
    run.add_argument("--condition", choices=("baseline", "routed"), required=True)
    run.add_argument("--model", required=True, help="SoCLaaS model id, for example qwen3-vl:32b")
    run.add_argument("--rpm", type=float, default=2.0)
    run.add_argument("--timeout", type=int, default=240)
    run.add_argument("--max-retries", type=int, default=0)
    run.add_argument("--max-output-tokens", type=int, default=2400)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--manifest", type=Path,
                     help="input JSONL; defaults to the original 50-sample pilot")
    run.add_argument(
        "--retry-failed-only", action="store_true",
        help="retry saved failed calls once; do not process unstarted samples",
    )

    summary = commands.add_parser("summary", help="rebuild metrics from saved outputs")
    summary.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "prepare":
        records, config = prepare_pilot(seed=args.seed,
                                        evidence_sleep=args.evidence_sleep)
        print(f"Prepared {len(records)} samples at {config['manifest']}")
        print(f"Labels: {config['label_counts']}; subtypes: {config['verdict_subtype_counts']}")
        print(f"Evidence coverage: {config['evidence_coverage']}")
        print("Evidence source: M4FC released reverse-image-search URLs; Serper: not used")
        print(f"Planned model calls: {config['model_calls']}")
        return

    if args.command == "run":
        manifest = args.manifest or OUTPUT_ROOT / "input_manifest.jsonl"
        if not manifest.is_file():
            raise SystemExit("Pilot manifest not found. Run the `prepare` command first.")
        records = _read_jsonl(manifest)
        if not records:
            raise SystemExit(f"Manifest has no samples: {manifest}")
        output_dir = args.output_dir or OUTPUT_ROOT / _model_slug(args.model)
        run_condition(
            records, condition=args.condition, model=args.model,
            output_root=output_dir, rpm=args.rpm, timeout=args.timeout,
            max_retries=args.max_retries,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature,
            retry_failed_only=args.retry_failed_only,
        )
        return

    if args.command == "prepare-extra-false":
        records, config = prepare_additional_false(
            seed=args.seed, evidence_sleep=args.evidence_sleep)
        print(f"Prepared {len(records)} additional false samples at {config['manifest']}")
        print(f"Subtypes: {config['verdict_subtype_counts']}")
        print(f"Evidence coverage: {config['evidence_coverage']}")
        print("Evidence source: M4FC released reverse-image-search URLs; Serper: not used")
        print(f"Additional calls for baseline and routed: {config['model_calls_for_two_conditions']}")
        return

    if args.command == "summary":
        result = summarize(args.output_dir)
        print(f"Wrote summary for {args.output_dir}")
        print(result)

