"""Retest prior cross-modal false positives with the revised routed prompt."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .prompts import prompt_manifest
from .runner import run_condition, write_manifest
from .soclaas import SoCLaaSClient
from .status import StatusWriter


TARGET_CLASSES = (
    "real",
    "textual_veracity_distortion",
    "visual_veracity_distortion",
)
REQUIRED_INPUT_FIELDS = (
    "sample_id", "index", "image_path", "text", "direct_evidence",
    "inverse_evidence", "evidence_hash", "ground_truth_binary",
    "ground_truth_class",
)


def _read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest_success_by_id(rows):
    by_id = {}
    for row in rows:
        if (row.get("sample_id") and not row.get("error")
                and row.get("predicted_class")):
            by_id[row["sample_id"]] = row
    return by_id


def select_diagnostic_rows(routed_rows, baseline_rows, unified_rows,
                           samples_per_class=8, seed=2026):
    """Sample prior cross-modal errors evenly across non-cross-modal truth classes."""
    routed = _latest_success_by_id(routed_rows)
    baseline = _latest_success_by_id(baseline_rows)
    unified = _latest_success_by_id(unified_rows)
    candidates = defaultdict(list)
    for sample_id, row in routed.items():
        truth = row.get("ground_truth_class")
        if (row.get("predicted_class") == "cross_modal_consistency_distortion"
                and truth in TARGET_CLASSES):
            candidates[truth].append(row)

    rng = random.Random(seed)
    selected = []
    for label in TARGET_CLASSES:
        pool = sorted(candidates[label], key=lambda row: row["sample_id"])
        if len(pool) < samples_per_class:
            raise ValueError(
                f"Need {samples_per_class} prior cross-modal errors for {label}; "
                f"found {len(pool)}")
        selected.extend(rng.sample(pool, samples_per_class))

    selections = []
    records = []
    for row in selected:
        missing = [key for key in REQUIRED_INPUT_FIELDS if key not in row]
        if missing:
            raise ValueError(f"Source row {row.get('sample_id')} lacks {missing}")
        sample_id = row["sample_id"]
        records.append({key: row.get(key) for key in REQUIRED_INPUT_FIELDS}
                       | {"validation_index": row.get("validation_index")})
        selections.append({
            "sample_id": sample_id,
            "ground_truth_class": row["ground_truth_class"],
            "previous_routed_class": row.get("predicted_class"),
            "previous_routed_judgement": row.get("predicted_binary"),
            "previous_selected_skills": row.get("selected_skills", []),
            "previous_routed_response": row.get("raw_response", ""),
            "baseline_class": baseline.get(sample_id, {}).get("predicted_class"),
            "baseline_judgement": baseline.get(sample_id, {}).get("predicted_binary"),
            "unified_class": unified.get(sample_id, {}).get("predicted_class"),
            "unified_judgement": unified.get(sample_id, {}).get("predicted_binary"),
        })
    return records, selections, {label: len(candidates[label]) for label in TARGET_CLASSES}


def write_selection_report(output_dir, selections, candidate_counts,
                           samples_per_class, seed):
    path = output_dir / "selection.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for row in selections:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "selection_summary.json").write_text(
        json.dumps({
            "sampling": "random, stratified by ground-truth class",
            "selection_rule": "previous Qwen3-VL-32B routed prediction was cross-modal, "
                              "but ground truth was real, textual, or visual",
            "seed": seed,
            "samples_per_class": samples_per_class,
            "candidate_counts": candidate_counts,
            "selected_count": len(selections),
        }, indent=2) + "\n", encoding="utf-8")


def write_analysis(output_dir, comparison_dir=None):
    selected = _read_rows(output_dir / "selection.jsonl")
    current = _latest_success_by_id(_read_rows(output_dir / "routed.jsonl"))
    prior_revision = {}
    if comparison_dir:
        comparison_path = Path(comparison_dir) / "routed.jsonl"
        if comparison_path.is_file():
            prior_revision = _latest_success_by_id(_read_rows(comparison_path))
    totals = defaultdict(Counter)
    route_counts = Counter()
    for item in selected:
        result = current.get(item["sample_id"], {})
        truth = item["ground_truth_class"]
        totals[truth]["n"] += 1
        totals[truth]["previous_crossmodal"] += (
            item["previous_routed_class"] == "cross_modal_consistency_distortion")
        totals[truth]["new_crossmodal"] += (
            result.get("predicted_class") == "cross_modal_consistency_distortion")
        totals[truth]["previous_correct"] += (
            item["previous_routed_class"] == truth)
        totals[truth]["new_correct"] += (result.get("predicted_class") == truth)
        totals[truth]["new_binary_correct"] += (
            result.get("predicted_binary") == ("Real" if truth == "real" else "Fake"))
        route_counts[tuple(result.get("selected_skills") or [])] += 1

    lines = [
        "# Routing refinement diagnostic",
        "",
        "This targeted subset contains prior Qwen3-VL-32B routed errors where the old",
        "prediction was cross-modal but the ground-truth class was real, textual, or visual.",
        "It tests the revised prompt on those cases. It is not an unbiased benchmark estimate.",
        "",
        "## Matched prompt comparison",
        "",
        "| Condition | Exact class correct | Binary judgement correct | Cross-modal predictions |",
        "|---|---:|---:|---:|",
    ]
    comparison_rows = {
        "Baseline": lambda item: (item.get("baseline_class"), item.get("baseline_judgement")),
        "Original routed": lambda item: (item.get("previous_routed_class"),
                                          item.get("previous_routed_judgement")),
    }
    if prior_revision:
        comparison_rows["Routed revision 1"] = lambda item: (
            prior_revision.get(item["sample_id"], {}).get("predicted_class"),
            prior_revision.get(item["sample_id"], {}).get("predicted_binary"),
        )
    comparison_rows["Routed revision 2"] = lambda item: (
        current.get(item["sample_id"], {}).get("predicted_class"),
        current.get(item["sample_id"], {}).get("predicted_binary"),
    )
    for condition, get_prediction in comparison_rows.items():
        exact = binary = cross = 0
        for item in selected:
            predicted_class, predicted_binary = get_prediction(item)
            truth = item["ground_truth_class"]
            exact += predicted_class == truth
            binary += predicted_binary == ("Real" if truth == "real" else "Fake")
            cross += predicted_class == "cross_modal_consistency_distortion"
        lines.append(
            f"| {condition} | {exact}/{len(selected)} | {binary}/{len(selected)} "
            f"| {cross}/{len(selected)} |"
        )
    lines.extend([
        "",
        "| Ground-truth class | Samples | Old cross-modal | New cross-modal | Old exact class | New exact class | New binary correct |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label in TARGET_CLASSES:
        c = totals[label]
        n = c["n"]
        if not n:
            continue
        lines.append(
            f"| {label} | {n} | {c['previous_crossmodal']} | {c['new_crossmodal']} "
            f"| {c['previous_correct']} | {c['new_correct']} | {c['new_binary_correct']} |"
        )
    lines.extend(["", "## New route selections", ""])
    for route, count in sorted(route_counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"- {', '.join(route) if route else '(none reported)'}: {count}")
    (output_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path,
                        default=Path("results/serper_skill_scaling/qwen3_vl_32b"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/serper_skill_scaling/routing_refinement_24_v2"))
    parser.add_argument("--comparison-dir", type=Path,
                        default=Path("results/serper_skill_scaling/routing_refinement_24"))
    parser.add_argument("--image-root", type=Path, default=Path("data/MMFakeBench_val"))
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model", default="qwen3-vl:32b")
    parser.add_argument("--rpm", type=float, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=2400)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--phase", choices=("prepare", "run", "all"), default="all")
    args = parser.parse_args()
    if args.samples_per_class <= 0:
        parser.error("--samples-per-class must be positive")

    source_paths = {name: args.source_dir / f"{name}.jsonl"
                    for name in ("baseline", "unified", "routed")}
    for path in source_paths.values():
        if not path.is_file():
            parser.error(f"Required source run is missing: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, selections, candidate_counts = select_diagnostic_rows(
        _read_rows(source_paths["routed"]), _read_rows(source_paths["baseline"]),
        _read_rows(source_paths["unified"]), args.samples_per_class, args.seed,
    )
    write_manifest(records, args.output_dir / "input_manifest.jsonl")
    write_selection_report(args.output_dir, selections, candidate_counts,
                           args.samples_per_class, args.seed)
    config = {
        "schema": "routing-refinement-diagnostic-v1",
        "source_files": {name: str(path) for name, path in source_paths.items()},
        "source_hashes": {name: _sha256(path) for name, path in source_paths.items()},
        "comparison_dir": str(args.comparison_dir),
        "model": args.model,
        "skill_bundle_hash": prompt_manifest()["skill_bundle_hash"],
        "routed_instruction_hash": prompt_manifest()["instruction_hashes"]["routed"],
        "sample_count": len(records),
        "samples_per_ground_truth_class": args.samples_per_class,
        "candidate_counts": candidate_counts,
        "seed": args.seed,
        "rpm": args.rpm,
        "temperature": args.temperature,
        "max_output_tokens": args.max_output_tokens,
    }
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Diagnostic configuration changed; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(records)} samples: {candidate_counts}", flush=True)
    if args.phase == "prepare":
        return

    client = SoCLaaSClient(model=args.model, timeout=args.timeout,
                           max_retries=args.max_retries)
    client.provider = "soclaas"
    status = StatusWriter(args.output_dir / "status.md")
    status.start()
    try:
        run_condition(
            records, "routed", args.image_root,
            args.output_dir / "routed.jsonl", status,
            rpm=args.rpm, concurrency=1,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temperature, timeout=args.timeout,
            max_retries=args.max_retries, client=client,
        )
        write_analysis(args.output_dir, args.comparison_dir)
        status.close(phase="finished", message="Routing refinement diagnostic complete.")
    except Exception:
        status.close(phase="failed", message="Diagnostic stopped; rerun the same command to resume.")
        raise


if __name__ == "__main__":
    main()
