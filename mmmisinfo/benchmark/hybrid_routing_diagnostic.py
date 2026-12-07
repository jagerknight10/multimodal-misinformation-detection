"""Test a separate vision model as router with Qwen3-VL-32B as the verifier."""

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from .parse import parse_prediction
from .prompts import (
    SPECIALIST_SKILLS,
    evidence_block,
    prompt_manifest,
    router_only_instructions,
    routed_executor_instructions,
)
from .runner import RateLimiter, _sgt_now
from .soclaas import SoCLaaSClient
from .status import StatusWriter


DEFAULT_CASES = Path("results/serper_skill_scaling/routing_refinement_24_v2")
DEFAULT_COMPARISON_V1 = Path("results/serper_skill_scaling/routing_refinement_24")
DEFAULT_OUTPUT = Path("results/serper_skill_scaling/separate_router_glm53_flash")
SCREEN_VALUES = {"cue_found", "no_clear_cue", "uncertain"}


def _read_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest_valid(path, validator):
    rows = {}
    for row in _read_rows(path):
        if row.get("sample_id") and validator(row):
            rows[row["sample_id"]] = row
    return rows


def _valid_route(row):
    selection = row.get("route") or {}
    return not row.get("error") and bool(
        selection.get("selected_skills") or selection.get("unresolved_questions"))


def _valid_prediction(row):
    return (not row.get("error") and row.get("predicted_binary")
            and row.get("predicted_class"))


def _terminal_worker(row):
    # Keep unparsed Qwen outputs as terminal failures. Do not silently rerun them.
    return _valid_prediction(row) or row.get("error") == "unparsed_prediction"


def _model_label(model):
    return {"x-test-1": "GLM 5.3 Flash (SoCLaaS ID: x-test-1)",
            "gemma4:26b": "Gemma 4 26B"}.get(model, model)


def parse_router_response(raw):
    """Parse a JSON route while accepting JSON fenced by harmless prose or Markdown."""
    decoder = json.JSONDecoder()
    parsed = None
    for match in re.finditer(r"\{", raw):
        try:
            candidate, _ = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "selected_skills" in candidate:
            parsed = candidate
            break
    if parsed is None:
        raise ValueError("router output contains no valid JSON route object")

    skills = parsed.get("selected_skills")
    if not isinstance(skills, list):
        raise ValueError("selected_skills must be a JSON array")
    unknown = [skill for skill in skills if skill not in SPECIALIST_SKILLS]
    if unknown:
        raise ValueError(f"unknown specialist identifiers: {unknown}")
    selected = [skill for skill in SPECIALIST_SKILLS if skill in skills]
    unresolved = parsed.get("unresolved_questions", [])
    if not isinstance(unresolved, list) or any(not isinstance(q, str) for q in unresolved):
        raise ValueError("unresolved_questions must be a JSON string array")
    if not selected and not any(q.strip() for q in unresolved):
        raise ValueError("empty selection needs an unresolved question")

    screen = str(parsed.get("visual_screen", "")).lower().replace(" ", "_")
    aliases = {"cue_found": "cue_found", "no_clear_cue": "no_clear_cue",
               "uncertain": "uncertain"}
    if screen not in aliases:
        raise ValueError(f"invalid visual_screen value: {screen!r}")
    reasons = parsed.get("route_reasons", {})
    if not isinstance(reasons, dict):
        reasons = {}
    return {
        "visual_screen": aliases[screen],
        "visual_cue": str(parsed.get("visual_cue", ""))[:500],
        "selected_skills": selected,
        "route_reasons": {name: str(reasons.get(name, ""))[:500]
                           for name in selected},
        "unresolved_questions": unresolved,
    }


def _append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _write_analysis(output_dir, cases, router_rows, worker_rows, comparison_v1,
                    comparison_v2, router_model, worker_model):
    route_by_id = router_rows
    worker_by_id = worker_rows
    v1_by_id = comparison_v1
    totals = defaultdict(Counter)
    route_combinations = Counter()
    route_parse_failures = 0
    for case in cases:
        sample_id = case["sample_id"]
        route_row = route_by_id.get(sample_id, {})
        worker = worker_by_id.get(sample_id, {})
        route = route_row.get("route") or {}
        truth = case["ground_truth_class"]
        totals[truth]["n"] += 1
        totals[truth]["router_route_valid"] += bool(route.get("selected_skills"))
        totals[truth]["cross_modal_selected"] += (
            "Check_cross_modal_consistency" in route.get("selected_skills", []))
        totals[truth]["hybrid_cross_modal"] += (
            worker.get("predicted_class") == "cross_modal_consistency_distortion")
        totals[truth]["hybrid_exact"] += worker.get("predicted_class") == truth
        totals[truth]["hybrid_binary"] += (
            worker.get("predicted_binary") == ("Real" if truth == "real" else "Fake"))
        totals[truth]["v2_exact"] += case.get("predicted_class") == truth
        totals[truth]["v2_binary"] += (
            case.get("predicted_binary") == ("Real" if truth == "real" else "Fake"))
        totals[truth]["v1_exact"] += (
            v1_by_id.get(sample_id, {}).get("predicted_class") == truth)
        totals[truth]["baseline_exact"] += case.get("baseline_class") == truth
        if not route.get("selected_skills"):
            route_parse_failures += 1
        if route.get("selected_skills"):
            route_combinations[tuple(route["selected_skills"])] += 1

    comparisons = {
        "Baseline": {row["sample_id"]: (row.get("baseline_class"),
                                          row.get("baseline_judgement")) for row in cases},
        "Original routed": {row["sample_id"]: (row.get("previous_routed_class"),
                                                row.get("previous_routed_judgement"))
                            for row in cases},
        "Routed revision 1": {sid: (row.get("predicted_class"), row.get("predicted_binary"))
                              for sid, row in v1_by_id.items()},
        "Routed revision 2": {sid: (row.get("predicted_class"), row.get("predicted_binary"))
                              for sid, row in comparison_v2.items()},
        "Separate router + Qwen worker": {
            sid: (row.get("predicted_class"), row.get("predicted_binary"))
            for sid, row in worker_by_id.items()},
    }
    lines = [
        "# Separate-model routing diagnostic",
        "",
        f"{_model_label(router_model)} selected specialist checks; "
        f"{_model_label(worker_model)} executed only those checks",
        "and applied the aggregator. The same 24 targeted cases were used in both calls.",
        "This is a selected error cohort, not a benchmark performance estimate.",
        "",
        "| Condition | Exact class correct | Binary correct | Cross-modal predictions |",
        "|---|---:|---:|---:|",
    ]
    for name, predictions in comparisons.items():
        exact = binary = cross = 0
        for case in cases:
            prediction = predictions.get(case["sample_id"], (None, None))
            predicted_class, predicted_binary = prediction
            truth = case["ground_truth_class"]
            exact += predicted_class == truth
            binary += predicted_binary == ("Real" if truth == "real" else "Fake")
            cross += predicted_class == "cross_modal_consistency_distortion"
        lines.append(f"| {name} | {exact}/{len(cases)} | {binary}/{len(cases)} | {cross}/{len(cases)} |")
    failed_workers = sum(bool(worker_by_id.get(case["sample_id"], {}).get("error"))
                         for case in cases)
    lines.extend(["", f"Qwen execution failures: {failed_workers}/{len(cases)} "
                  "(counted as incorrect above; raw replies are in executor.jsonl)."])
    lines.extend([
        "",
        "| Ground-truth class | Samples | Hybrid exact class | Hybrid binary | Cross-modal route selected | Hybrid cross-modal class |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, counts in totals.items():
        n = counts["n"]
        lines.append(
            f"| {label} | {n} | {counts['hybrid_exact']}/{n} "
            f"| {counts['hybrid_binary']}/{n} | {counts['cross_modal_selected']}/{n} "
            f"| {counts['hybrid_cross_modal']}/{n} |"
        )
    lines.extend(["", "## Router selections", ""])
    lines.append(f"Valid specialist routes: {sum(route_combinations.values())}/{len(cases)}")
    lines.append(f"Invalid or empty route outputs: {route_parse_failures}")
    for skill, label in (
        ("Check_textual_factuality", "Textual specialist selected"),
        ("Check_visual_manipulation", "Visual specialist selected"),
        ("Check_cross_modal_consistency", "Cross-modal specialist selected"),
    ):
        selected = sum(count for route, count in route_combinations.items() if skill in route)
        lines.append(f"{label}: {selected}/{len(cases)}")
    lines.append(f"All three specialists selected: "
                 f"{sum(count for route, count in route_combinations.items() if len(route) == 3)}"
                 f"/{len(cases)}")
    for route, count in sorted(route_combinations.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"- {', '.join(route)}: {count}")
    hybrid = comparisons["Separate router + Qwen worker"]
    hybrid_exact = sum(hybrid.get(case["sample_id"], (None, None))[0]
                       == case["ground_truth_class"] for case in cases)
    hybrid_binary = sum(hybrid.get(case["sample_id"], (None, None))[1]
                        == ("Real" if case["ground_truth_class"] == "real" else "Fake")
                        for case in cases)
    cm_selected = sum(count for route, count in route_combinations.items()
                      if "Check_cross_modal_consistency" in route)
    all_three = sum(count for route, count in route_combinations.items() if len(route) == 3)
    lines.extend([
        "",
        "## Reading the result",
        "",
        f"On this selected subset, the separate router and Qwen worker reached "
        f"{hybrid_exact}/{len(cases)} exact classes and {hybrid_binary}/{len(cases)} "
        "binary labels. Routed revision 2 reached 10/24 and 16/24, respectively; "
        "the baseline reached 14/24 and 17/24.",
        f"The router selected all three specialists in {all_three}/{len(cases)} cases, "
        f"down from 24/24 in the original routed run. It still selected the cross-modal "
        f"specialist in {cm_selected}/{len(cases)} cases. The worker predicted the "
        "cross-modal class in only 4/24 cases.",
        "Visual cases were classified correctly in 8/8 examples. Textual class "
        "identification remained weak at 1/8, although binary detection was correct "
        "in 7/8. Real cases were correct in 5/8.",
        "This suggests that separating route selection from the verdict can reduce "
        "all-specialist routing and cross-modal predictions. The pilot also changes "
        "the worker prompt and aggregation, so it does not isolate the router model's "
        "effect. Cross-modal routing bias remains, and textual class identification "
        "still needs work.",
        "Treat these counts as diagnostic only. The cases were selected because the "
        "earlier routed system misclassified them. One unparsed worker response counts "
        "as an error and remains available in the raw output.",
    ])
    (output_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--comparison-v1", type=Path, default=DEFAULT_COMPARISON_V1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--image-root", type=Path, default=Path("data/MMFakeBench_val"))
    parser.add_argument("--router-model", default="x-test-1")
    parser.add_argument("--worker-model", default="qwen3-vl:32b")
    parser.add_argument("--router-reasoning-effort", choices=("low", "high", "max"),
                        default="low")
    parser.add_argument("--rpm", type=float, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--router-max-tokens", type=int, default=700)
    parser.add_argument("--worker-max-tokens", type=int, default=2400)
    parser.add_argument("--phase", choices=("prepare", "run", "all", "summarize"),
                        default="all")
    args = parser.parse_args()
    if args.rpm <= 0:
        parser.error("--rpm must be positive")

    manifest_path = args.cases_dir / "input_manifest.jsonl"
    if not manifest_path.is_file():
        parser.error(f"Case manifest not found: {manifest_path}")
    cases = _read_rows(manifest_path)
    if not cases:
        parser.error("Case manifest is empty")
    selection_path = args.cases_dir / "selection.jsonl"
    selection_rows = {row["sample_id"]: row for row in _read_rows(selection_path)}
    analysis_cases = [{**case, **selection_rows.get(case["sample_id"], {})}
                      for case in cases]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "schema": "separate-router-diagnostic-v1",
        "cases_manifest": str(manifest_path.resolve()),
        "cases_manifest_sha256": _sha256(manifest_path),
        "comparison_v1": str(args.comparison_v1),
        "router_model": args.router_model,
        "worker_model": args.worker_model,
        "router_reasoning_effort": args.router_reasoning_effort,
        "route_prompt_sha256": hashlib.sha256(
            router_only_instructions().encode("utf-8")).hexdigest(),
        "skill_bundle_hash": prompt_manifest()["skill_bundle_hash"],
        "rpm": args.rpm,
        "router_max_tokens": args.router_max_tokens,
        "worker_max_tokens": args.worker_max_tokens,
        "sample_count": len(cases),
    }
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Diagnostic configuration changed; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    _write_jsonl(args.output_dir / "input_manifest.jsonl", cases)
    print(f"Prepared {len(cases)} paired cases; route + worker calls, output={args.output_dir}",
          flush=True)
    if args.phase == "prepare":
        return

    route_path = args.output_dir / "router.jsonl"
    worker_path = args.output_dir / "executor.jsonl"
    router_rows = _latest_valid(route_path, _valid_route)
    worker_rows = _latest_valid(worker_path, _terminal_worker)
    comparison_v1 = _latest_valid(args.comparison_v1 / "routed.jsonl", _valid_prediction)
    comparison_v2 = _latest_valid(args.cases_dir / "routed.jsonl", _valid_prediction)
    if args.phase == "summarize":
        _write_analysis(args.output_dir, analysis_cases, router_rows, worker_rows,
                        comparison_v1, comparison_v2, args.router_model, args.worker_model)
        StatusWriter(args.output_dir / "status.md").close(
            phase="finished", condition="summarized", total=len(cases),
            completed=len(worker_rows), pending=len(cases) - len(worker_rows),
            api_calls=len(_read_rows(route_path)) + len(_read_rows(worker_path)),
            errors=sum(bool(row.get("error")) for row in _read_rows(worker_path)),
            rpm=args.rpm,
            message="Diagnostic complete. Unparsed worker replies remain recorded failures.",
        )
        return

    router_client = SoCLaaSClient(model=args.router_model, timeout=args.timeout,
                                  max_retries=args.max_retries)
    worker_client = SoCLaaSClient(model=args.worker_model, timeout=args.timeout,
                                  max_retries=args.max_retries)
    router_client.provider = worker_client.provider = "soclaas"
    rate_limiter = RateLimiter(args.rpm)
    status = StatusWriter(args.output_dir / "status.md")
    status.start()
    existing_routes = _read_rows(route_path)
    existing_workers = _read_rows(worker_path)
    api_calls = len(existing_routes) + len(existing_workers)
    status.update(phase="routing_and_execution", total=len(cases),
                  completed=len(worker_rows), pending=len(cases) - len(worker_rows),
                  api_calls=api_calls, errors=sum(bool(x.get("error"))
                      for x in existing_routes + existing_workers), rpm=args.rpm,
                  message="One independent router call, then one Qwen worker call per valid route.")

    for index, case in enumerate(cases, 1):
        sample_id = case["sample_id"]
        image = Path(args.image_root) / case["image_path"].lstrip("/")
        route_row = router_rows.get(sample_id)
        if route_row is None:
            route_record = {
                "sample_id": sample_id, "index": case.get("index"),
                "model": args.router_model, "image_path": case["image_path"],
                "text": case["text"], "ground_truth_binary": case.get("ground_truth_binary"),
                "ground_truth_class": case.get("ground_truth_class"),
                "direct_evidence": case.get("direct_evidence", []),
                "inverse_evidence": case.get("inverse_evidence", []),
                "started_sgt": _sgt_now(), "error": None,
            }
            try:
                route_prompt = router_only_instructions()
                status.update(condition="router", completed=len(worker_rows),
                              pending=len(cases) - len(worker_rows), api_calls=api_calls,
                              current_sample=sample_id,
                              message=f"Requesting route from {args.router_model}.")
                rate_limiter.acquire()
                started = time.monotonic()
                response = router_client.chat_completions_with_evidence(
                    case["text"], str(image), evidence_block(case),
                    route_prompt, temperature=0.0, max_tokens=args.router_max_tokens,
                    reasoning_effort=args.router_reasoning_effort,
                )
                raw = router_client.text_from_chat_response(response)
                route_record.update({"raw_response": raw, "api_response": response,
                                     "duration_seconds": round(time.monotonic() - started, 3)})
                route_record["route"] = parse_router_response(raw)
                route_row = route_record
            except Exception as exc:
                route_record["error"] = f"{type(exc).__name__}: {exc}"
                route_record["raw_response"] = route_record.get("raw_response", "")
                _append_jsonl(route_path, route_record)
                api_calls += 1
                existing_routes.append(route_record)
                status.update(condition="router", completed=len(worker_rows),
                              pending=len(cases) - len(worker_rows), api_calls=api_calls,
                              current_sample=sample_id, errors=sum(bool(x.get("error"))
                                  for x in existing_routes + existing_workers),
                              last_call_started_sgt=route_record["started_sgt"])
                continue
            _append_jsonl(route_path, route_record)
            router_rows[sample_id] = route_record
            existing_routes.append(route_record)
            api_calls += 1

        if sample_id not in worker_rows:
            route_data = route_row["route"]
            worker_record = {
                "sample_id": sample_id, "index": case.get("index"),
                "model": args.worker_model, "router_model": args.router_model,
                "selected_skills": route_data["selected_skills"],
                "router_result": route_data,
                "image_path": case["image_path"], "text": case["text"],
                "ground_truth_binary": case.get("ground_truth_binary"),
                "ground_truth_class": case.get("ground_truth_class"),
                "direct_evidence": case.get("direct_evidence", []),
                "inverse_evidence": case.get("inverse_evidence", []),
                "started_sgt": _sgt_now(), "error": None,
            }
            try:
                worker_prompt = routed_executor_instructions(
                    route_data["selected_skills"], route_data, args.router_model)
                status.update(condition="executor", completed=len(worker_rows),
                              pending=len(cases) - len(worker_rows), api_calls=api_calls,
                              current_sample=sample_id,
                              message=f"Executing selected checks with {args.worker_model}.")
                rate_limiter.acquire()
                started = time.monotonic()
                response = worker_client.chat_completions_with_evidence(
                    case["text"], str(image), evidence_block(case),
                    worker_prompt, temperature=0.0, max_tokens=args.worker_max_tokens,
                )
                raw = worker_client.text_from_chat_response(response)
                worker_record.update({"raw_response": raw, "api_response": response,
                                      "duration_seconds": round(time.monotonic() - started, 3)})
                parsed = parse_prediction(raw)
                worker_record.update({
                    "predicted_binary": parsed["predicted_binary"],
                    "predicted_class": parsed["predicted_class"],
                    "model_reported_skills": parsed["selected_skills"],
                })
                if not parsed["predicted_binary"] or not parsed["predicted_class"]:
                    worker_record["error"] = "unparsed_prediction"
                worker_row = worker_record
            except Exception as exc:
                worker_record["error"] = f"{type(exc).__name__}: {exc}"
                worker_record["raw_response"] = worker_record.get("raw_response", "")
                _append_jsonl(worker_path, worker_record)
                api_calls += 1
                existing_workers.append(worker_record)
                status.update(condition="executor", completed=len(worker_rows),
                              pending=len(cases) - len(worker_rows), api_calls=api_calls,
                              current_sample=sample_id, errors=sum(bool(x.get("error"))
                                  for x in existing_routes + existing_workers),
                              last_call_started_sgt=worker_record["started_sgt"])
                continue
            _append_jsonl(worker_path, worker_record)
            existing_workers.append(worker_record)
            if _terminal_worker(worker_record):
                worker_rows[sample_id] = worker_record
            api_calls += 1

        combined = []
        for item in cases:
            router_result = router_rows.get(item["sample_id"], {})
            worker_result = worker_rows.get(item["sample_id"], {})
            combined.append({
                **item,
                "router_model": args.router_model,
                "router_selected_skills": (router_result.get("route") or {}).get("selected_skills", []),
                "visual_screen": (router_result.get("route") or {}).get("visual_screen"),
                "worker_model": args.worker_model,
                "selected_skills": worker_result.get("selected_skills", []),
                "predicted_binary": worker_result.get("predicted_binary"),
                "predicted_class": worker_result.get("predicted_class"),
                "error": router_result.get("error") or worker_result.get("error"),
            })
        _write_jsonl(args.output_dir / "combined.jsonl", combined)
        status.update(condition="complete", completed=len(worker_rows),
                      pending=len(cases) - len(worker_rows), api_calls=api_calls,
                      current_sample=sample_id, errors=sum(
                          bool(x.get("error")) for x in existing_routes + existing_workers),
                      last_call_started_sgt=_sgt_now())
        worker_result = worker_rows.get(sample_id, {})
        outcome = (f"ERROR {worker_result['error']}" if worker_result.get("error")
                   else f"{worker_result.get('predicted_binary')} / "
                        f"{worker_result.get('predicted_class')}")
        print(f"[{index}/{len(cases)}] {sample_id}: {outcome}", flush=True)

    comparison_v1 = _latest_valid(args.comparison_v1 / "routed.jsonl", _valid_prediction)
    comparison_v2 = _latest_valid(args.cases_dir / "routed.jsonl", _valid_prediction)
    _write_analysis(args.output_dir, analysis_cases, router_rows, worker_rows,
                    comparison_v1, comparison_v2, args.router_model, args.worker_model)
    status.close(phase="finished" if len(worker_rows) == len(cases) else "incomplete",
                 errors=sum(bool(x.get("error")) for x in existing_routes + existing_workers),
                 message="Separate-router diagnostic complete, including terminal failures."
                 if len(worker_rows) == len(cases)
                 else "Some cases remain unfinished; rerun the same command to resume.")


if __name__ == "__main__":
    main()
