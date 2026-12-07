"""Compare multimodal routing models on a fixed, stratified sample."""

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from .hybrid_routing_diagnostic import parse_router_response
from .prompts import evidence_block, router_only_instructions, skill_bundle_manifest
from .runner import RateLimiter, _sgt_now
from .soclaas import SoCLaaSClient
from .status import StatusWriter


DEFAULT_INPUT = Path("results/serper_skill_scaling/qwen3_vl_32b/input_manifest.jsonl")
DEFAULT_OUTPUT = Path("results/serper_skill_scaling/router_benchmark_50_parallel_v2")
DEFAULT_MODELS = ("qwen3-vl:32b", "x-test-1", "x-test-2", "x-test-3")
STRATA = {
    "real": 13,
    "textual_veracity_distortion": 13,
    "visual_veracity_distortion": 12,
    "cross_modal_consistency_distortion": 12,
}
TARGET_SKILL = {
    "textual_veracity_distortion": "Check_textual_factuality",
    "visual_veracity_distortion": "Check_visual_manipulation",
    "cross_modal_consistency_distortion": "Check_cross_modal_consistency",
}
DISPLAY_NAMES = {
    "qwen3-vl:32b": "Qwen 3 VL 32B",
    "x-test-1": "GLM 5.3 Flash",
    "x-test-2": "DeepSeek V4.1 Flash 1017",
    "x-test-3": "Qwen 3.8 Flash Next",
}
REASONING_EFFORTS = {
    "x-test-1": "low",
    "x-test-2": "none",
    "x-test-3": "none",
}


def _read_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(model):
    return re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_").lower()


def _select_cases(records, seed):
    by_class = defaultdict(list)
    for row in records:
        label = row.get("ground_truth_class")
        if label in STRATA:
            by_class[label].append(row)
    selected = []
    rng = random.Random(seed)
    for label, count in STRATA.items():
        candidates = sorted(by_class[label], key=lambda row: row["sample_id"])
        if len(candidates) < count:
            raise ValueError(f"Not enough {label} examples: need {count}, found {len(candidates)}")
        selected.extend(rng.sample(candidates, count))
    rng.shuffle(selected)
    return selected


def _latest_terminal(path):
    latest = {}
    for row in _read_rows(path):
        sample_id = row.get("sample_id")
        if not sample_id:
            continue
        if row.get("route") or row.get("error_kind") == "unparsed_route":
            latest[sample_id] = row
        elif row.get("error_kind") == "api_error":
            latest.pop(sample_id, None)
    return latest


def _route_file(output_dir, model):
    return Path(output_dir) / f"{_slug(model)}.jsonl"


def _make_summary(output_dir, cases, models):
    sample_note = (
        "The diagnostic sample oversamples visual distortions and does not estimate "
        "full-benchmark routing rates."
        if len(cases) == sum(STRATA.values()) else
        "The full aligned input manifest was used."
    )
    lines = [
        "# Router model comparison",
        "",
        f"The same {len(cases)} samples were sent to each vision-capable router.",
        sample_note,
        "",
        "A route is not annotated in MMFakeBench. Primary-specialist coverage below",
        "is a proxy based on the ground-truth distortion class, not a gold route label.",
        "",
        "| Router | Valid routes | Avg. specialists | All three | Cross-modal selected |",
        "|---|---:|---:|---:|---:|",
    ]
    model_routes = {}
    for model in models:
        rows = _latest_terminal(_route_file(output_dir, model))
        model_routes[model] = rows
        valid = [row for row in rows.values() if row.get("route")]
        count = len(cases)
        total_selected = sum(len(row["route"]["selected_skills"]) for row in valid)
        all_three = sum(len(row["route"]["selected_skills"]) == 3 for row in valid)
        cross = sum("Check_cross_modal_consistency" in row["route"]["selected_skills"]
                    for row in valid)
        lines.append(
            f"| {DISPLAY_NAMES.get(model, model)} | {len(valid)}/{count} "
            f"| {total_selected / len(valid):.2f}" if valid else
            f"| {DISPLAY_NAMES.get(model, model)} | 0/{count} | n/a"
        )
        if valid:
            lines[-1] += f" | {all_three}/{len(valid)} | {cross}/{len(valid)} |"
        else:
            lines[-1] += " | 0/0 | 0/0 |"

    lines.extend([
        "",
        "| Router | Text target covered | Visual target covered | Cross-modal target covered |",
        "|---|---:|---:|---:|",
    ])
    for model in models:
        rows = model_routes[model]
        parts = []
        for label in ("textual_veracity_distortion", "visual_veracity_distortion",
                      "cross_modal_consistency_distortion"):
            target = TARGET_SKILL[label]
            group = [case for case in cases if case["ground_truth_class"] == label]
            covered = sum(
                target in (rows.get(case["sample_id"], {}).get("route") or {})
                .get("selected_skills", [])
                for case in group
            )
            parts.append(f"{covered}/{len(group)}")
        lines.append(f"| {DISPLAY_NAMES.get(model, model)} | " + " | ".join(parts) + " |")

    lines.extend(["", "## Cross-modal selection by ground-truth class", "",
                  "| Router | Real | Textual | Visual | Cross-modal |",
                  "|---|---:|---:|---:|---:|"])
    for model in models:
        rows = model_routes[model]
        cells = []
        for label in STRATA:
            group = [case for case in cases if case["ground_truth_class"] == label]
            selected = sum(
                "Check_cross_modal_consistency" in
                (rows.get(case["sample_id"], {}).get("route") or {}).get("selected_skills", [])
                for case in group
            )
            cells.append(f"{selected}/{len(group)}")
        lines.append(f"| {DISPLAY_NAMES.get(model, model)} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Errors and route output", ""])
    for model in models:
        path = _route_file(output_dir, model)
        attempts = _read_rows(path)
        errors = [row for row in attempts if row.get("error_kind")]
        routes = model_routes[model]
        lines.append(
            f"- {DISPLAY_NAMES.get(model, model)}: {len(routes)} terminal samples, "
            f"{len(errors)} saved errors, {len(attempts)} call records."
        )
    lines.extend([
        "",
        "Review each model's JSONL for route reasons and raw responses. The",
        "cross-modal selection rate and all-three rate measure over-routing signals;",
        "they do not by themselves prove that a route is wrong. Use target coverage",
        "and a manual review of route reasons together before choosing a router.",
    ])
    (Path(output_dir) / "analysis.md").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--image-root", type=Path, default=Path("data/MMFakeBench_val"))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--rpm", type=float, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--stagger-start-seconds", type=float, default=1.0)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=500)
    parser.add_argument("--phase", choices=("prepare", "run", "all", "summarize"),
                        default="all")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if args.rpm <= 0:
        parser.error("--rpm must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    if args.stagger_start_seconds < 0:
        parser.error("--stagger-start-seconds cannot be negative")
    if not args.input.is_file():
        parser.error(f"Input manifest not found: {args.input}")

    source_rows = _read_rows(args.input)
    if args.samples == sum(STRATA.values()):
        selected = _select_cases(source_rows, args.seed)
    elif args.samples == len(source_rows):
        # Full evaluation: route every row in the frozen manifest, in its saved order.
        selected = source_rows
        labels = [row.get("ground_truth_class") for row in selected]
        if any(label not in STRATA for label in labels):
            raise ValueError("Full input manifest contains an unknown ground-truth class")
        if len({row.get("sample_id") for row in selected}) != len(selected):
            raise ValueError("Full input manifest contains duplicate sample IDs")
    else:
        parser.error(
            f"--samples must be {sum(STRATA.values())} for the diagnostic sample "
            f"or {len(source_rows)} to route the full input manifest"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.output_dir / "input_manifest.jsonl"
    _write_rows(input_path, selected)
    skill_manifest = skill_bundle_manifest()
    route_prompt = router_only_instructions()
    config = {
        "schema": "router-model-comparison-v1",
        "source_manifest": str(args.input.resolve()),
        "source_manifest_sha256": _sha256(args.input),
        "input_manifest_sha256": _sha256(input_path),
        "model_ids": args.models,
        "display_names": {model: DISPLAY_NAMES.get(model, model) for model in args.models},
        "samples": len(selected),
        "strata": dict(Counter(row["ground_truth_class"] for row in selected)),
        "seed": args.seed,
        "rpm_per_model": args.rpm,
        "concurrency": args.concurrency,
        "stagger_start_seconds": args.stagger_start_seconds,
        "max_output_tokens": args.max_output_tokens,
        "reasoning_effort": {model: REASONING_EFFORTS.get(model, "provider default")
                             for model in args.models},
        "router_prompt_sha256": hashlib.sha256(route_prompt.encode()).hexdigest(),
        "skill_bundle_hash": skill_manifest["bundle_hash"],
        "skill_files": skill_manifest["files"],
    }
    config_path = args.output_dir / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        resume_fields = (
            "schema", "source_manifest", "source_manifest_sha256",
            "input_manifest_sha256", "model_ids", "samples", "strata", "seed",
            "rpm_per_model", "concurrency", "stagger_start_seconds",
            "max_output_tokens", "reasoning_effort", "router_prompt_sha256",
        )
        changed = [field for field in resume_fields
                   if previous.get(field) != config.get(field)]
        if changed:
            raise ValueError(
                "Benchmark inputs or routing settings changed; use a new output "
                "directory: " + ", ".join(changed))
        # Non-routing skills may change without invalidating saved route decisions.
        # The router prompt hash above must remain identical to resume safely.
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(selected)} samples across {len(args.models)} routers "
          f"({len(selected) * len(args.models)} calls planned).", flush=True)
    if args.phase == "prepare":
        return

    if args.phase == "summarize":
        _make_summary(args.output_dir, selected, args.models)
        return

    status = StatusWriter(args.output_dir / "status.md")
    status.start()

    progress_lock = Lock()
    completed_by_model = {
        model: len(_latest_terminal(_route_file(args.output_dir, model)))
        for model in args.models
    }
    state = {
        "calls": sum(len(_read_rows(_route_file(args.output_dir, model)))
                     for model in args.models),
        "errors": sum(bool(row.get("error_kind")) for model in args.models
                      for row in _read_rows(_route_file(args.output_dir, model))),
    }

    def run_model(model, model_index):
        path = _route_file(args.output_dir, model)
        done = _latest_terminal(path)
        client = SoCLaaSClient(model=model, timeout=args.timeout,
                               max_retries=args.max_retries)
        client.provider = "soclaas"
        limiter = RateLimiter(args.rpm)
        if model_index:
            time.sleep(model_index * args.stagger_start_seconds)
        for index, case in enumerate(selected, 1):
            if case["sample_id"] in done:
                continue
            record = {
                "sample_id": case["sample_id"], "model": model,
                "display_name": DISPLAY_NAMES.get(model, model),
                "index": case.get("index"), "ground_truth_class": case["ground_truth_class"],
                "image_path": case["image_path"], "text": case["text"],
                "direct_evidence": case.get("direct_evidence", []),
                "inverse_evidence": case.get("inverse_evidence", []),
                "started_sgt": _sgt_now(), "error": None,
            }
            with progress_lock:
                completed = sum(completed_by_model.values())
                calls = state["calls"]
                errors = state["errors"]
            status.update(phase="routing", condition=DISPLAY_NAMES.get(model, model),
                          total=len(selected) * len(args.models), completed=completed,
                          pending=len(selected) * len(args.models) - completed,
                          api_calls=calls, errors=errors, rpm=f"{args.rpm} per model",
                          current_sample=case["sample_id"],
                          message="One worker per model is routing the same sample set.")
            started = None
            try:
                limiter.acquire()
                started = time.monotonic()
                kwargs = {}
                if model in REASONING_EFFORTS:
                    kwargs["reasoning_effort"] = REASONING_EFFORTS[model]
                response = client.chat_completions_with_evidence(
                    case["text"], str(args.image_root / case["image_path"].lstrip("/")),
                    evidence_block(case), route_prompt, temperature=0.0,
                    max_tokens=args.max_output_tokens, **kwargs,
                )
                record["api_response"] = response
                raw = client.text_from_chat_response(response)
                record.update({
                    "raw_response": raw,
                    "duration_seconds": round(time.monotonic() - started, 3),
                })
                try:
                    record["route"] = parse_router_response(raw)
                except (ValueError, TypeError) as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    record["error_kind"] = "unparsed_route"
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["error_kind"] = "api_error"
                if started is not None:
                    record["duration_seconds"] = round(time.monotonic() - started, 3)
            _append_row(path, record)
            terminal = bool(record.get("route") or
                            record.get("error_kind") == "unparsed_route")
            with progress_lock:
                state["calls"] += 1
                state["errors"] += bool(record.get("error_kind"))
                if terminal:
                    completed_by_model[model] += 1
                completed = sum(completed_by_model.values())
                calls = state["calls"]
                errors = state["errors"]
            if terminal:
                done[case["sample_id"]] = record
            outcome = (", ".join(record["route"]["selected_skills"])
                       if record.get("route") else f"ERROR {record.get('error')}")
            print(f"[{DISPLAY_NAMES.get(model, model)}] {index}/{len(selected)} "
                  f"{case['sample_id']}: {outcome}", flush=True)
            status.update(phase="routing", condition=DISPLAY_NAMES.get(model, model),
                          total=len(selected) * len(args.models), completed=completed,
                          pending=len(selected) * len(args.models) - completed,
                          api_calls=calls, errors=errors, rpm=f"{args.rpm} per model",
                          current_sample=case["sample_id"],
                          last_call_started_sgt=record["started_sgt"],
                          last_call_duration_seconds=record.get("duration_seconds", "-"))

    with ThreadPoolExecutor(max_workers=min(args.concurrency, len(args.models))) as pool:
        futures = [pool.submit(run_model, model, index)
                   for index, model in enumerate(args.models)]
        for future in futures:
            future.result()

    _make_summary(args.output_dir, selected, args.models)
    completed = sum(len(_latest_terminal(_route_file(args.output_dir, model)))
                    for model in args.models)
    total = len(selected) * len(args.models)
    status.close(phase="finished" if completed == total else "incomplete",
                 condition="complete" if completed == total else "resume needed",
                 total=total, completed=completed, pending=total - completed,
                 api_calls=state["calls"], errors=state["errors"],
                 rpm=f"{args.rpm} per model",
                 message="Router comparison complete. Check analysis.md."
                 if completed == total else
                 "Some API calls failed. Rerun the same command to resume.")


if __name__ == "__main__":
    main()
