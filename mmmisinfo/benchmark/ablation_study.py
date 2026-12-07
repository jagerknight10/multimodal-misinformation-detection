"""Run a balanced diagnostic ablation of routed misinformation skills."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .data import resolve_image
from .parse import parse_prediction
from .prompts import (_benchmark_evidence_rules, _read_skill, evidence_block,
                      routed_skill_instructions)
from .soclaas import SoCLaaSClient


CORE_SUCCESS_IDS = (
    "serper-131", "serper-309", "serper-674", "serper-815", "serper-880",
)
CORE_FAILURE_IDS = (
    "serper-10", "serper-376", "serper-564", "serper-603", "serper-737",
)

CONDITIONS = ("routed_no_evidence", "forced_minimal_route")
CLASS_TO_ROUTE = {
    "real": ("Check_textual_factuality", "Check_cross_modal_consistency"),
    "textual_veracity_distortion": ("Check_textual_factuality",),
    "visual_veracity_distortion": ("Check_visual_manipulation",),
    "cross_modal_consistency_distortion": ("Check_cross_modal_consistency",),
}
SKILL_FILE = {
    "Check_textual_factuality": "textual",
    "Check_visual_manipulation": "visual",
    "Check_cross_modal_consistency": "cross_modal",
}


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _by_id(path):
    return {row["sample_id"]: row for row in _read_jsonl(path)}


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _forced_route_instructions():
    sections = [
        "DIAGNOSTIC FORCED-ROUTE ABLATION:\n"
        "The evaluation runner supplies an exact minimal route. Do not run the router "
        "and do not execute any specialist outside that route. Execute the supplied "
        "specialist workflow or workflows, then return one final benchmark label.",
        "SHARED EVIDENCE ADJUDICATION RULES:\n" + _benchmark_evidence_rules(),
    ]
    for identifier, file_name in SKILL_FILE.items():
        sections.append(f"SPECIALIST WORKFLOW - {identifier}:\n" + _read_skill(file_name))
    sections.append(
        "End with exactly these three plain lines:\n"
        "Selected skills: <the supplied exact specialist identifiers>\n"
        "Judgement: <Real or Fake>\n"
        "Class: <real, textual_veracity_distortion, visual_veracity_distortion, "
        "or cross_modal_consistency_distortion>"
    )
    return "\n\n".join(sections)


def _evidence_for(condition, record):
    if condition == "routed_no_evidence":
        return (
            "PRE-RETRIEVED EVIDENCE:\n"
            "DIRECT TEXT-LED EVIDENCE:\n(none supplied)\n"
            "INVERSE IMAGE-LED EVIDENCE:\n(none supplied)"
        )
    route = CLASS_TO_ROUTE[record["ground_truth_class"]]
    return (
        evidence_block(record)
        + "\n\nDIAGNOSTIC FORCED ROUTE: "
        + ",".join(route)
    )


def _instructions_for(condition):
    if condition == "routed_no_evidence":
        return routed_skill_instructions()
    if condition == "forced_minimal_route":
        return _forced_route_instructions()
    raise ValueError(condition)


def _is_correct(row):
    return row.get("predicted_class") == row.get("ground_truth_class")


def _select_cohort(existing, count, success):
    if count <= 0 or count % len(CLASS_TO_ROUTE):
        raise ValueError("cases per cohort must be a positive multiple of four")
    quota = count // len(CLASS_TO_ROUTE)
    required = CORE_SUCCESS_IDS if success else CORE_FAILURE_IDS
    selected = list(required)
    by_class = {label: [] for label in CLASS_TO_ROUTE}
    for sample_id in selected:
        row = existing["baseline"][sample_id]
        routed = existing["routed"][sample_id]
        expected = (_is_correct(routed) and not _is_correct(row)) if success else (
            _is_correct(row) and not _is_correct(routed))
        if not expected:
            raise ValueError(f"Core case {sample_id} no longer matches its cohort")
        by_class[row["ground_truth_class"]].append(sample_id)
    if any(len(values) > quota for values in by_class.values()):
        raise ValueError("Core cases exceed the requested per-class quota")

    candidates = []
    for sample_id, row in existing["baseline"].items():
        if sample_id in selected or sample_id not in existing["routed"]:
            continue
        routed = existing["routed"][sample_id]
        belongs = (_is_correct(routed) and not _is_correct(row)) if success else (
            _is_correct(row) and not _is_correct(routed))
        if belongs:
            candidates.append((row.get("index", 0), sample_id, row))
    candidates.sort()

    for label in CLASS_TO_ROUTE:
        needed = quota - len(by_class[label])
        used_families = {
            Path(existing["baseline"][sample_id]["image_path"]).parent.name
            for sample_id in by_class[label]
        }
        matching = [(sample_id, row) for _, sample_id, row in candidates
                    if row["ground_truth_class"] == label]
        diverse = [(sample_id, row) for sample_id, row in matching
                   if Path(row["image_path"]).parent.name not in used_families]
        ordered = diverse + [(sample_id, row) for sample_id, row in matching
                             if (sample_id, row) not in diverse]
        for sample_id, row in ordered:
            if needed == 0:
                break
            if sample_id in selected:
                continue
            selected.append(sample_id)
            by_class[label].append(sample_id)
            used_families.add(Path(row["image_path"]).parent.name)
            needed -= 1
        if needed:
            raise ValueError(f"Not enough {label} cases for the requested cohort")
    return selected


def _seed_completed(seed_dir, output_dir, selected_ids):
    if seed_dir is None or not Path(seed_dir).exists():
        return 0
    copied = 0
    selected_ids = set(selected_ids)
    for condition in CONDITIONS:
        source = Path(seed_dir) / f"{condition}.jsonl"
        target = Path(output_dir) / f"{condition}.jsonl"
        if not source.exists() or target.exists():
            continue
        rows = [row for row in _read_jsonl(source)
                if row.get("sample_id") in selected_ids]
        with target.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        copied += len(rows)
    return copied


def prepare(source_dir, output_dir, cases_per_cohort=20, seed_dir=None):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    existing = {name: _by_id(source_dir / f"{name}.jsonl")
                for name in ("baseline", "unified", "routed")}
    success_ids = _select_cohort(existing, cases_per_cohort, success=True)
    failure_ids = _select_cohort(existing, cases_per_cohort, success=False)
    sample_ids = success_ids + failure_ids
    records = []
    for position, sample_id in enumerate(sample_ids):
        missing = [name for name, rows in existing.items() if sample_id not in rows]
        if missing:
            raise ValueError(f"{sample_id} missing from {missing}")
        row = dict(existing["baseline"][sample_id])
        row["ablation_index"] = position
        row["cohort"] = ("routed_success" if position < cases_per_cohort
                         else "routed_failure")
        records.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "input_manifest.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = {
        "schema": "routed-skill-ablation-v2",
        "source_dir": str(source_dir),
        "model": existing["routed"][sample_ids[0]]["model"],
        "cases_per_cohort": cases_per_cohort,
        "samples_per_class_per_cohort": cases_per_cohort // len(CLASS_TO_ROUTE),
        "sample_ids": sample_ids,
        "cohorts": {"routed_success": success_ids,
                    "routed_failure": failure_ids},
        "existing_conditions": ["baseline", "unified", "routed"],
        "new_ablation_conditions": list(CONDITIONS),
        "total_ablation_calls": len(sample_ids) * len(CONDITIONS),
    }
    seeded = _seed_completed(seed_dir, output_dir, sample_ids)
    config["seeded_completed_calls"] = seeded
    config["new_api_calls"] = config["total_ablation_calls"] - seeded
    (output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return records, existing


def _completed(path):
    if not Path(path).exists():
        return {}
    return {row["sample_id"]: row for row in _read_jsonl(path)
            if row.get("sample_id") and
            (row.get("predicted_class") or row.get("error") == "unparsed_prediction")}


def _write_status(output_dir, completed, total, condition="-", sample_id="-",
                  outcome="-"):
    text = "\n".join([
        "# Routed-skill ablation status", "",
        f"- Completed: `{completed}/{total}`",
        f"- Pending: `{total - completed}`",
        f"- Condition: `{condition}`",
        f"- Current sample: `{sample_id}`",
        f"- Last outcome: `{outcome}`", "",
    ])
    path = Path(output_dir) / "status.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def run(records, output_dir, model, image_root, rpm, timeout, max_retries,
        max_output_tokens):
    output_dir = Path(output_dir)
    client = SoCLaaSClient(model=model, timeout=timeout, max_retries=max_retries)
    interval = 60.0 / rpm
    total_calls = len(records) * len(CONDITIONS)
    completed_calls = sum(len(_completed(output_dir / f"{name}.jsonl"))
                          for name in CONDITIONS)
    _write_status(output_dir, completed_calls, total_calls)
    for condition in CONDITIONS:
        output = output_dir / f"{condition}.jsonl"
        prior = _completed(output)
        instructions = _instructions_for(condition)
        for record in records:
            sample_id = record["sample_id"]
            if sample_id in prior:
                continue
            rendered_evidence = _evidence_for(condition, record)
            base = {
                "sample_id": sample_id,
                "ablation_index": record["ablation_index"],
                "cohort": record["cohort"],
                "condition": condition,
                "provider": "soclaas",
                "model": model,
                "image_path": record["image_path"],
                "text": record["text"],
                "ground_truth_binary": record["ground_truth_binary"],
                "ground_truth_class": record["ground_truth_class"],
                "direct_evidence": record["direct_evidence"],
                "inverse_evidence": record["inverse_evidence"],
                "rendered_evidence": rendered_evidence,
                "instructions_hash": _sha256(instructions),
                "rendered_evidence_hash": _sha256(rendered_evidence),
                "forced_route": list(CLASS_TO_ROUTE[record["ground_truth_class"]])
                                if condition == "forced_minimal_route" else None,
                "error": None,
            }
            started = time.monotonic()
            try:
                image = resolve_image(image_root, record["image_path"])
                response = client.chat_completions_with_evidence(
                    record["text"], str(image), rendered_evidence, instructions,
                    temperature=0, max_tokens=max_output_tokens,
                )
                raw = client.text_from_chat_response(response)
                base.update({
                    "raw_response": raw,
                    "api_response": response,
                    "runtime_seconds": response.get("_runtime_seconds"),
                    "usage": response.get("usage"),
                })
                base.update(parse_prediction(raw))
                if not base.get("predicted_binary") or not base.get("predicted_class"):
                    base["error"] = "unparsed_prediction"
            except Exception as exc:
                base.update({"raw_response": "", "error": repr(exc)})
            base["call_duration_seconds"] = round(time.monotonic() - started, 3)
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(base, ensure_ascii=False) + "\n")
            completed_calls += 1
            outcome = base.get("predicted_class") or f"ERROR {base['error']}"
            _write_status(output_dir, completed_calls, total_calls, condition,
                          sample_id, outcome)
            print(f"[{condition}] {completed_calls}/{total_calls} {sample_id} {outcome}",
                  flush=True)
            if completed_calls < total_calls:
                time.sleep(interval)


def analyse(source_dir, output_dir):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    rows = {name: _by_id(source_dir / f"{name}.jsonl")
            for name in ("baseline", "unified", "routed")}
    rows.update({name: _by_id(output_dir / f"{name}.jsonl") for name in CONDITIONS})
    manifest = _read_jsonl(output_dir / "input_manifest.jsonl")
    entries = []
    for record in manifest:
        sample_id = record["sample_id"]
        gold = rows["baseline"][sample_id]["ground_truth_class"]
        predictions = {name: data[sample_id].get("predicted_class")
                       for name, data in rows.items()}
        correctness = {name: value == gold for name, value in predictions.items()}
        if correctness["routed"] and not correctness["routed_no_evidence"]:
            finding = "Retrieved evidence is necessary for the routed success."
        elif not correctness["routed"] and correctness["forced_minimal_route"]:
            finding = "Routing or multi-specialist aggregation causes the failure."
        elif correctness["routed"] and not correctness["forced_minimal_route"]:
            finding = "Combining specialists is necessary for the routed success."
        elif not correctness["routed"] and not correctness["forced_minimal_route"]:
            finding = "The error remains after routing is removed; specialist reasoning or evidence is insufficient."
        else:
            finding = "The result is stable across the tested ablations."
        entries.append({
            "sample_id": sample_id,
            "cohort": record["cohort"],
            "caption": rows["baseline"][sample_id]["text"],
            "image_path": rows["baseline"][sample_id]["image_path"],
            "ground_truth_class": gold,
            "predictions": predictions,
            "correct": correctness,
            "ablation_finding": finding,
            "full_responses": {name: data[sample_id].get("raw_response", "")
                               for name, data in rows.items()},
        })
    summary = {
        "schema": "routed-skill-ablation-analysis-v2",
        "case_count": len(entries),
        "conditions": list(rows),
        "correct_counts": {
            name: sum(entry["correct"][name] for entry in entries) for name in rows
        },
        "entries": entries,
    }
    (output_dir / "analysis.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        f"# {len(entries)}-case routed-skill ablation", "",
        (f"{sum(e['cohort'] == 'routed_success' for e in entries)} routed improvements "
         f"and {sum(e['cohort'] == 'routed_failure' for e in entries)} routed "
         "regressions were tested."), "",
        "| Case | Cohort | Gold | Baseline | Unified | Routed | No evidence | Forced route | Finding |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in entries:
        p = entry["predictions"]
        lines.append(
            f"| {entry['sample_id']} | {entry['cohort']} | {entry['ground_truth_class']} "
            f"| {p['baseline']} | {p['unified']} | {p['routed']} "
            f"| {p['routed_no_evidence']} | {p['forced_minimal_route']} "
            f"| {entry['ablation_finding']} |"
        )
    (output_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "run", "analyse", "all"),
                        default="prepare")
    parser.add_argument("--source-dir", type=Path,
                        default=Path("results/serper_skill_scaling/qwen3_vl_32b"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/serper_skill_scaling/ablation_40"))
    parser.add_argument("--seed-dir", type=Path,
                        default=Path("results/serper_skill_scaling/ablation_10"))
    parser.add_argument("--cases-per-cohort", type=int, default=20)
    parser.add_argument("--image-root", type=Path, default=Path("data/MMFakeBench_val"))
    parser.add_argument("--model", default="qwen3-vl:32b")
    parser.add_argument("--rpm", type=float, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=2400)
    args = parser.parse_args()
    records, _ = prepare(args.source_dir, args.output_dir, args.cases_per_cohort,
                         args.seed_dir)
    if args.phase in ("run", "all"):
        run(records, args.output_dir, args.model, args.image_root, args.rpm,
            args.timeout, args.max_retries, args.max_output_tokens)
    if args.phase in ("analyse", "all"):
        summary = analyse(args.source_dir, args.output_dir)
        print(json.dumps(summary["correct_counts"], indent=2))
    elif args.phase == "prepare":
        total = len(records) * len(CONDITIONS)
        complete = sum(len(_completed(args.output_dir / f"{name}.jsonl"))
                       for name in CONDITIONS)
        print(f"Prepared {len(records)} cases; {complete}/{total} calls are complete "
              f"and {total - complete} remain.")


if __name__ == "__main__":
    main()
