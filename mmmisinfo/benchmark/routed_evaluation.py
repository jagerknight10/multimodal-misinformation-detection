"""Run routed verification using one frozen, shared router output."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .data import resolve_image
from .parse import parse_prediction
from .prompts import evidence_block, prompt_manifest, routed_executor_instructions
from .runner import RateLimiter, _sgt_now, write_manifest
from .soclaas import SoCLaaSClient
from .status import StatusWriter


def _read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _latest_terminal(path):
    successes, format_failures = {}, {}
    if not Path(path).exists():
        return {}
    for row in _read_jsonl(path):
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            continue
        if (not row.get("error") and row.get("predicted_binary")
                and row.get("predicted_class")):
            successes[sample_id] = row
            format_failures.pop(sample_id, None)
        elif row.get("error") == "unparsed_prediction" and sample_id not in successes:
            format_failures[sample_id] = row
    return {**format_failures, **successes}


def _append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_routes(path, sample_ids, expected_model):
    rows = _read_jsonl(path)
    routes = {}
    failures = {}
    for row in rows:
        sample_id = str(row.get("sample_id", ""))
        if sample_id not in sample_ids:
            continue
        route = row.get("route") or {}
        if row.get("model") != expected_model:
            failures[sample_id] = f"{sample_id}: unexpected router model {row.get('model')}"
        elif row.get("error_kind") or not (
                route.get("selected_skills") or route.get("unresolved_questions")):
            # Route files are append-only. Keep earlier failed attempts for
            # audit, but do not let them invalidate a later successful retry.
            failures.setdefault(sample_id, f"{sample_id}: route missing or failed")
        else:
            routes[sample_id] = row
            failures.pop(sample_id, None)
    missing = sample_ids - set(routes)
    if missing:
        examples = [failures.get(sid, f"{sid}: route missing")
                    for sid in sorted(missing)][:8]
        raise ValueError(
            f"Need one valid route for every input sample. Valid routes: "
            f"{len(routes)}/{len(sample_ids)}. Examples: {'; '.join(examples)}"
        )
    return routes, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Frozen 1,000-row input manifest")
    parser.add_argument("--routes", type=Path, required=True,
                        help="JSONL produced by the shared router")
    parser.add_argument("--router-model", required=True)
    parser.add_argument("--model", required=True, help="Specialist executor model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=Path("data/MMFakeBench_val"))
    parser.add_argument("--rpm", type=float, default=2)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high"))
    args = parser.parse_args()
    if args.rpm <= 0:
        parser.error("--rpm must be positive")

    records = _read_jsonl(args.input)
    if not records:
        parser.error("Input manifest is empty")
    by_id = {str(row["sample_id"]): row for row in records}
    if len(by_id) != len(records):
        parser.error("Input manifest has duplicate sample IDs")
    routes, route_rows = _load_routes(args.routes, set(by_id), args.router_model)
    prompt_hashes = {}
    for sample_id, route_row in routes.items():
        instructions = routed_executor_instructions(
            route_row["route"]["selected_skills"], route_row["route"], args.router_model)
        prompt_hashes[sample_id] = _sha256_text(instructions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "routed.jsonl"
    write_manifest(records, args.output_dir / "input_manifest.jsonl")
    config = {
        "schema": "shared-router-routed-evaluation-v1",
        "input_manifest": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "route_file": str(args.routes.resolve()),
        "route_file_sha256": hashlib.sha256(args.routes.read_bytes()).hexdigest(),
        "router_model": args.router_model,
        "executor_model": args.model,
        "skill_bundle_hash": prompt_manifest()["skill_bundle_hash"],
        "reasoning_effort": args.reasoning_effort or "provider_default",
        "max_output_tokens": args.max_output_tokens,
        "temperature": args.temperature,
        "sample_count": len(records),
    }
    config_path = args.output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Run configuration changed; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    completed = _latest_terminal(output)
    for sample_id, row in completed.items():
        expected_hash = prompt_hashes[sample_id]
        if row.get("executor_prompt_hash") != expected_hash:
            raise ValueError(
                f"Saved output prompt differs for {sample_id}; use a new output directory")
        if row.get("route_file_sha256") != config["route_file_sha256"]:
            raise ValueError(
                f"Saved route file differs for {sample_id}; use a new output directory")

    client = SoCLaaSClient(model=args.model, timeout=args.timeout,
                           max_retries=args.max_retries)
    client.provider = "soclaas"
    status = StatusWriter(args.output_dir / "status.md")
    status.start()
    pending = [sid for sid in by_id if sid not in completed]
    limiter = RateLimiter(args.rpm)
    errors = 0
    calls = 0
    status.update(phase="running_routed", condition="routed", total=len(records),
                  completed=len(completed), pending=len(pending), rpm=args.rpm,
                  message=f"Using cached routes from {args.router_model}.")
    print(f"[routed:{args.model}] {len(pending)} pending, "
          f"{len(completed)}/{len(records)} terminal; output={output}", flush=True)

    for ordinal, sample_id in enumerate(pending, 1):
        record = by_id[sample_id]
        route_row = routes[sample_id]
        route = route_row["route"]
        instructions = routed_executor_instructions(
            route["selected_skills"], route, args.router_model)
        base = {
            "sample_id": sample_id,
            "index": record.get("index"),
            "condition": "routed_shared_router",
            "provider": "soclaas",
            "model": args.model,
            "router_model": args.router_model,
            "router_selected_skills": route["selected_skills"],
            "selected_skills": route["selected_skills"],
            "route_result": route,
            "image_path": record.get("image_path"),
            "text": record.get("text"),
            "ground_truth_binary": record.get("ground_truth_binary"),
            "ground_truth_class": record.get("ground_truth_class"),
            "direct_evidence": record.get("direct_evidence", []),
            "inverse_evidence": record.get("inverse_evidence", []),
            "evidence_hash": record.get("evidence_hash"),
            "route_file_sha256": config["route_file_sha256"],
            "executor_prompt_hash": prompt_hashes[sample_id],
            "reasoning_effort": args.reasoning_effort or "provider_default",
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "started_sgt": _sgt_now(),
            "error": None,
        }
        try:
            image = resolve_image(args.image_root, record["image_path"])
            limiter.acquire()
            started = time.monotonic()
            kwargs = {"temperature": args.temperature,
                      "max_tokens": args.max_output_tokens}
            if args.reasoning_effort is not None:
                kwargs["reasoning_effort"] = args.reasoning_effort
            response = client.chat_completions_with_evidence(
                record["text"], str(image), evidence_block(record), instructions,
                **kwargs)
            raw = client.text_from_chat_response(response)
            parsed = parse_prediction(raw)
            base.update({
                "raw_response": raw,
                "api_response": response,
                "duration_seconds": round(time.monotonic() - started, 3),
                "predicted_binary": parsed["predicted_binary"],
                "predicted_class": parsed["predicted_class"],
                "model_reported_skills": parsed["selected_skills"],
            })
            if not parsed["predicted_binary"] or not parsed["predicted_class"]:
                base["error"] = "unparsed_prediction"
        except Exception as exc:
            base["raw_response"] = ""
            base["error"] = f"{type(exc).__name__}: {exc}"
        _append_jsonl(output, base)
        calls += 1
        if base.get("error"):
            errors += 1
        if not base.get("error") or base.get("error") == "unparsed_prediction":
            completed[sample_id] = base
        complete_count = len(completed)
        status.update(phase="running_routed", condition="routed",
                      total=len(records), completed=complete_count,
                      pending=len(records) - complete_count, api_calls=calls,
                      errors=errors, rpm=args.rpm, current_sample=sample_id,
                      last_call_started_sgt=base["started_sgt"],
                      last_call_duration_seconds=base.get("duration_seconds", "-"))
        result = (f"ERROR {base['error']}" if base.get("error") else
                  f"{base['predicted_binary']} / {base['predicted_class']}")
        print(f"[routed:{args.model}] {ordinal}/{len(pending)} {sample_id}: {result}",
              flush=True)

    final = _latest_terminal(output)
    retryable = len(records) - len(final)
    status.close(phase="incomplete" if retryable else ("finished_with_errors"
                 if any(row.get("error") for row in final.values()) else "finished"),
                 condition="routed", total=len(records), completed=len(final),
                 pending=retryable, api_calls=calls, errors=errors, rpm=args.rpm,
                 message=(f"{retryable} samples need a resume." if retryable else
                          "Routed evaluation complete."))
    print(f"[routed:{args.model}] complete {len(final)}/{len(records)}; "
          f"errors={errors}; output={output}", flush=True)


if __name__ == "__main__":
    main()
