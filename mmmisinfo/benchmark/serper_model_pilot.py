"""Run a balanced four-class model pilot on frozen Serper evidence."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from .data import select_stratified
from .prompts import CONDITIONS, prompt_manifest
from .runner import run_condition, write_manifest
from .serper_experiment import completed_smoke, validate_evidence
from .soclaas import SoCLaaSClient
from .status import StatusWriter


DEFAULT_EVIDENCE = Path("data/evidence/serper_full/evidence.jsonl")
DEFAULT_ANNOTATIONS = Path("data/MMFakeBench_val/source/MMFakeBench_val.json")
DEFAULT_IMAGE_ROOT = Path("data/MMFakeBench_val")
DEFAULT_OUTPUT = Path("results/serper_model_pilots")


def model_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_pilot(evidence: Path, annotations: Path, output_dir: Path,
                  model: str, sample_count: int, temperature: float,
                  max_output_tokens: int) -> list[dict]:
    if sample_count <= 0 or sample_count % 4:
        raise ValueError("sample-count must be a positive multiple of four")
    all_records = validate_evidence(evidence, annotations)
    records = select_stratified(all_records, sample_count)
    class_counts = {}
    for row in records:
        label = row["ground_truth_class"]
        class_counts[label] = class_counts.get(label, 0) + 1
    expected_per_class = sample_count // 4
    if len(class_counts) != 4 or set(class_counts.values()) != {expected_per_class}:
        raise ValueError(f"Pilot is not balanced across four classes: {class_counts}")

    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = output_dir / "evidence_snapshot.jsonl"
    if not snapshot.exists():
        temporary = snapshot.with_suffix(".tmp")
        shutil.copyfile(evidence, temporary)
        temporary.replace(snapshot)

    config = {
        "schema": "serper-balanced-model-pilot-v1",
        "model": model,
        "sample_count": sample_count,
        "samples_per_class": expected_per_class,
        "class_counts": class_counts,
        "evidence_snapshot": str(snapshot.resolve()),
        "evidence_sha256": file_hash(snapshot),
        "annotations_sha256": file_hash(annotations),
        "skill_bundle_hash": prompt_manifest()["skill_bundle_hash"],
        "conditions": list(CONDITIONS),
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    config_path = output_dir / "experiment_config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("Pilot inputs or settings changed; use a new output directory")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_manifest(records, output_dir / "input_manifest.jsonl")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", help="Output folder name; defaults to the model slug")
    parser.add_argument("--phase", choices=("check", "smoke", "full", "all"),
                        default="all")
    parser.add_argument("--sample-count", type=int, default=200)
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

    output_dir = args.output_root / (args.run_name or model_slug(args.model))
    records = prepare_pilot(
        args.evidence, args.annotations, output_dir, args.model,
        args.sample_count, args.temperature, args.max_output_tokens,
    )
    print(
        f"Balanced pilot ready: model={args.model}, samples={len(records)}, "
        f"per_class={len(records) // 4}, output={output_dir}",
        flush=True,
    )
    if args.phase == "check":
        return

    client = SoCLaaSClient(
        model=args.model, timeout=args.timeout, max_retries=args.max_retries,
    )
    client.provider = "soclaas"
    status = StatusWriter(output_dir / "status.md")
    status.start()
    try:
        if args.phase in ("smoke", "all"):
            smoke = select_stratified(records, 4)
            for condition in CONDITIONS:
                run_condition(
                    smoke, condition, args.image_root,
                    output_dir / f"{condition}.jsonl", status,
                    rpm=args.rpm, concurrency=1,
                    max_output_tokens=args.max_output_tokens,
                    temperature=args.temperature, timeout=args.timeout,
                    max_retries=args.max_retries, client=client,
                )
            completed_smoke(records, output_dir)
        if args.phase in ("full", "all"):
            completed_smoke(records, output_dir)
            for condition in CONDITIONS:
                run_condition(
                    records, condition, args.image_root,
                    output_dir / f"{condition}.jsonl", status,
                    rpm=args.rpm, concurrency=args.concurrency,
                    max_output_tokens=args.max_output_tokens,
                    temperature=args.temperature, timeout=args.timeout,
                    max_retries=args.max_retries, client=client,
                )
    except Exception as exc:
        status.close(phase="failed", message=f"Fatal error: {exc!r}")
        raise
    else:
        status.close(phase=f"finished_{args.phase}", message="Run finished")


if __name__ == "__main__":
    main()
