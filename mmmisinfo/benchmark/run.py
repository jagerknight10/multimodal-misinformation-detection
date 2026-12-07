import argparse
import json
from pathlib import Path

from .data import load_evidence, select_stratified
from .prompts import CONDITIONS
from .providers import create_client
from .recovery import select_recovery_records
from .runner import run_condition, write_manifest
from .status import StatusWriter


def main():
    parser = argparse.ArgumentParser(description="Run one fixed-evidence MMFakeBench condition.")
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--annotations", help="Validation JSON used to align image paths")
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--provider", choices=["gemini", "soclaas"], default="gemini")
    parser.add_argument("--condition", choices=[*CONDITIONS, "skill"], required=True,
                        help="'skill' is retained as an alias for 'unified'")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--selection", choices=["first", "stratified"], default="first")
    parser.add_argument("--retry-failures-from", type=Path,
                        help="Run only samples without a successful prediction in this JSONL")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--rpm", type=float, default=10)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"],
                        help="SoCLaaS reasoning effort, when the model supports it")
    parser.add_argument("--status", default="results/mmfakebench_status.md")
    parser.add_argument("--insecure-tls", action="store_true")
    args = parser.parse_args()
    records = load_evidence(args.evidence, annotations_path=args.annotations,
                            drop_unmatched=True)
    recovery_info = None
    if args.retry_failures_from:
        records, prior_successes = select_recovery_records(
            records, args.retry_failures_from)
        recovery_info = {
            "previous_output": str(args.retry_failures_from.resolve()),
            "reused_success_count": len(prior_successes),
            "recovery_sample_count": len(records),
            "recovery_sample_ids": [str(row["sample_id"]) for row in records],
        }
        print(
            f"Recovery selection: reuse {len(prior_successes)} prior successes; "
            f"run {len(records)} failed or missing samples.", flush=True,
        )
    if args.limit is not None:
        records = (select_stratified(records, args.limit) if args.selection == "stratified"
                   else records[:args.limit])
    status = StatusWriter(args.status)
    status.start()
    try:
        client = create_client(args.provider, timeout=args.timeout,
                               max_retries=args.max_retries,
                               insecure_tls=args.insecure_tls)
        manifest = Path(args.output).with_name("input_manifest.jsonl")
        write_manifest(records, manifest)
        if recovery_info is not None:
            recovery_path = Path(args.output).with_name("recovery_selection.json")
            recovery_path.write_text(json.dumps(recovery_info, indent=2) + "\n",
                                     encoding="utf-8")
        run_condition(records, args.condition, args.image_root, args.output, status,
                      rpm=args.rpm, concurrency=args.concurrency,
                      max_output_tokens=args.max_output_tokens, temperature=args.temperature,
                      timeout=args.timeout, max_retries=args.max_retries,
                      insecure_tls=args.insecure_tls, client=client,
                      reasoning_effort=args.reasoning_effort)
        expected_ids = {str(row["sample_id"]) for row in records}
        latest = {}
        output_path = Path(args.output)
        if output_path.is_file():
            for line in output_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("sample_id"):
                    latest[str(row["sample_id"])] = row
        terminal_ids = {
            sample_id for sample_id, row in latest.items()
            if sample_id in expected_ids and (
                not row.get("error") or row.get("error") == "unparsed_prediction"
            )
        }
        pending = expected_ids - terminal_ids
        errors = sum(bool(row.get("error")) for row in latest.values()
                     if str(row.get("sample_id")) in expected_ids)
        phase = "incomplete" if pending else "finished_with_errors" if errors else "finished"
        message = (
            f"{len(pending)} samples need a resume." if pending else
            f"Run complete with {errors} recorded errors." if errors else
            "Run complete."
        )
        status.close(phase=phase, condition=args.condition,
                     total=len(expected_ids), completed=len(terminal_ids),
                     pending=len(pending), errors=errors, message=message)
    except Exception as exc:
        status.close(phase="failed", message=f"Fatal error: {exc!r}")
        raise


if __name__ == "__main__":
    main()
