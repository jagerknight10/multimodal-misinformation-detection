"""Run one model under baseline, unified, and routed prompts on frozen Serper evidence."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .data import load_evidence, select_stratified
from .prompts import CONDITIONS, prompt_manifest
from .runner import run_condition, write_manifest
from .soclaas import SoCLaaSClient
from .status import StatusWriter


MODELS = {"qwen3.5:9b": "qwen3_5_9b", "qwen3-vl:32b": "qwen3_vl_32b"}
DEFAULT_EVIDENCE = Path("data/evidence/serper_full/evidence.jsonl")
DEFAULT_ANNOTATIONS = Path("data/MMFakeBench_val/source/MMFakeBench_val.json")
DEFAULT_IMAGE_ROOT = Path("data/MMFakeBench_val")
DEFAULT_OUTPUT = Path("results/serper_skill_scaling")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_evidence(path: Path, annotations: Path) -> list[dict]:
    """Require a complete, aligned 1,000-item collection before any model call."""
    if not path.is_file():
        raise ValueError(f"Evidence manifest not found: {path}")
    raw_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    if len(raw_rows) != 1000:
        raise ValueError(f"Expected 1,000 evidence rows; found {len(raw_rows)}")
    indices = [row.get("validation_index") for row in raw_rows]
    if sorted(indices) != list(range(1000)):
        raise ValueError("Evidence manifest must contain each validation index exactly once")
    for row in raw_rows:
        query = " ".join(row["text"].split()).strip()
        if row.get("search_query") != query:
            raise ValueError(f"Unexpected query for validation index {row['validation_index']}")
        if not Path(row.get("raw_response_path", "")).is_file():
            raise ValueError(f"Raw Serper response missing for index {row['validation_index']}")
    records = load_evidence(path, annotations_path=annotations, drop_unmatched=False)
    if len(records) != 1000:
        raise ValueError("Evidence could not be aligned to all 1,000 annotations")
    return records


def prepare_experiment(evidence: Path, annotations: Path, output_root: Path,
                       temperature: float, max_output_tokens: int) -> tuple[Path, list[dict]]:
    output_root.mkdir(parents=True, exist_ok=True)
    snapshot = output_root / "evidence_snapshot.jsonl"
    config_path = output_root / "experiment_config.json"
    if not snapshot.exists():
        validate_evidence(evidence, annotations)
        temporary = snapshot.with_suffix(".tmp")
        shutil.copyfile(evidence, temporary)
        temporary.replace(snapshot)
    records = validate_evidence(snapshot, annotations)
    config = {
        "schema": "serper-skill-scaling-v1",
        "evidence_snapshot": str(snapshot.resolve()),
        "evidence_sha256": file_hash(snapshot),
        "annotations_sha256": file_hash(annotations),
        "skill_bundle_hash": prompt_manifest()["skill_bundle_hash"],
        "conditions": list(CONDITIONS),
        "models": list(MODELS),
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "sample_count": len(records),
    }
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("Experiment inputs or settings changed; use a new output directory")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return snapshot, records


def completed_smoke(records: list[dict], output_dir: Path) -> None:
    sample_ids = {row["sample_id"] for row in select_stratified(records, 4)}
    for condition in CONDITIONS:
        path = output_dir / f"{condition}.jsonl"
        if not path.is_file():
            raise ValueError(f"Missing smoke output: {path}")
        rows = {row["sample_id"]: row for row in
                (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip())}
        for sample_id in sample_ids:
            row = rows.get(sample_id)
            if row is None:
                raise ValueError(f"Smoke output missing {sample_id} in {condition}")
            if row.get("error") not in (None, "unparsed_prediction"):
                raise ValueError(f"Smoke API failed for {sample_id} in {condition}: {row['error']}")
            if "raw_response" not in row:
                raise ValueError(f"Smoke raw output missing for {sample_id} in {condition}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--phase", choices=("check", "smoke", "full", "all"), default="all")
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rpm", type=float, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=2400)
    parser.add_argument("--temperature", type=float, default=0)
    args = parser.parse_args()
    if args.rpm <= 0 or args.concurrency < 1:
        parser.error("rpm and concurrency must be positive")

    snapshot, records = prepare_experiment(
        args.evidence, args.annotations, args.output_root,
        args.temperature, args.max_output_tokens)
    output_dir = args.output_root / MODELS[args.model]
    print(f"Evidence frozen: {snapshot} ({len(records)} rows); model={args.model}")
    if args.phase == "check":
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(records, output_dir / "input_manifest.jsonl")
    client = SoCLaaSClient(model=args.model, timeout=args.timeout,
                           max_retries=args.max_retries)
    client.provider = "soclaas"
    status = StatusWriter(output_dir / "status.md")
    status.start()
    try:
        if args.phase in ("smoke", "all"):
            smoke = select_stratified(records, 4)
            for condition in CONDITIONS:
                run_condition(smoke, condition, args.image_root,
                              output_dir / f"{condition}.jsonl", status,
                              rpm=args.rpm, concurrency=1,
                              max_output_tokens=args.max_output_tokens,
                              temperature=args.temperature, timeout=args.timeout,
                              max_retries=args.max_retries, client=client)
            completed_smoke(records, output_dir)
        if args.phase in ("full", "all"):
            completed_smoke(records, output_dir)
            for condition in CONDITIONS:
                run_condition(records, condition, args.image_root,
                              output_dir / f"{condition}.jsonl", status,
                              rpm=args.rpm, concurrency=args.concurrency,
                              max_output_tokens=args.max_output_tokens,
                              temperature=args.temperature, timeout=args.timeout,
                              max_retries=args.max_retries, client=client)
                if status.state.get("message", "").startswith("Stopped"):
                    raise RuntimeError("Model calls stopped after a timeout; resume later")
    except Exception as exc:
        status.close(phase="failed", message=f"Fatal error: {exc!r}")
        raise
    else:
        status.close(phase=f"finished_{args.phase}", message="Run finished")


if __name__ == "__main__":
    main()
