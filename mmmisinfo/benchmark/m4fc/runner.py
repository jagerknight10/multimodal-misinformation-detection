"""Resumable, paired M4FC baseline/routed evaluation with full raw outputs."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from ..soclaas import SoCLaaSClient
from .data import OUTPUT_ROOT, ROOT, _read_jsonl
from .prompts import evidence_text, instructions_for, prompt_hash, prompt_text


def parse_verdict(text):
    """Read only an explicit final verdict line; never infer from reasoning."""
    value = None
    for line in text.splitlines():
        clean = re.sub(r"^\s*(?:>\s*)+", "", line)
        clean = re.sub(r"[*`_]+", "", clean).strip()
        match = re.match(r"^(?:final\s+)?verdict\s*:\s*(true|false)\s*[.!]?\s*$",
                         clean, flags=re.IGNORECASE)
        if match:
            value = match.group(1).lower()
    return value


def _selected_skills(text):
    for line in text.splitlines():
        match = re.match(r"^\s*selected\s+skills?\s*:\s*(.*?)\s*$", line,
                         flags=re.IGNORECASE)
        if match:
            return [item.strip() for item in match.group(1).split(",")
                    if item.strip() and item.strip().lower() != "none"]
    return []


def _read_terminal_rows(path):
    rows = _read_jsonl(path)
    # Every saved call is terminal. A failed request or invalid answer is scored
    # as incorrect and is not repeated on resume.
    terminal = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if sample_id:
            terminal[sample_id] = row
    return terminal


def _read_all_rows(path):
    return _read_jsonl(path)


def _status(path, condition, model, total, completed, errors, started=False):
    text = "\n".join([
        "# M4FC pilot run status", "",
        f"- Condition: `{condition}`",
        f"- Model: `{model}`",
        f"- Completed: `{completed}/{total}`",
        f"- Pending: `{max(0, total - completed)}`",
        f"- Recorded errors: `{errors}`",
        f"- State: `{'running' if started else 'updated'}`", "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _score_row(row):
    return row.get("predicted_verdict") == row.get("ground_truth_coarse")


def run_condition(records, condition, model, output_root=OUTPUT_ROOT, rpm=2.0,
                  timeout=240, max_retries=0, max_output_tokens=2400,
                  temperature=0.0, client=None, retry_failed_only=False):
    if condition not in {"baseline", "routed"}:
        raise ValueError("condition must be baseline or routed")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"{condition}.jsonl"
    status_path = output_root / f"{condition}_status.md"
    client = client or SoCLaaSClient(model=model, timeout=timeout,
                                     max_retries=max_retries)
    instructions = instructions_for(condition)
    instruction_hash = prompt_hash(condition)
    manifest_ids = [row["sample_id"] for row in records]
    if len(manifest_ids) != len(set(manifest_ids)):
        raise ValueError("Input manifest contains duplicate sample IDs")

    prior_rows = _read_all_rows(output_path)
    prior = _read_terminal_rows(output_path)
    attempts = {}
    for row in prior_rows:
        sample_id = row.get("sample_id")
        if sample_id:
            attempts[sample_id] = max(attempts.get(sample_id, 0),
                                      int(row.get("attempt", 1)))
    records_by_id = {row["sample_id"]: row for row in records}
    for sample_id, row in prior.items():
        if sample_id not in records_by_id:
            raise ValueError(f"Saved sample {sample_id} is not in the current manifest.")
        if row.get("model") != client.model:
            raise ValueError(
                f"Saved model {row.get('model')!r} differs from {client.model!r}; "
                "use a new output directory for another model."
            )
        if row.get("condition") != condition:
            raise ValueError(f"Output file contains another condition: {sample_id}")
        if row.get("instructions_hash") != instruction_hash:
            raise ValueError("Prompt changed; use a new output directory.")
        expected_input_hash = hashlib.sha256(
            prompt_text(records_by_id[sample_id]).encode("utf-8")).hexdigest()
        if row.get("input_hash") != expected_input_hash:
            raise ValueError(
                f"Input or evidence changed for {sample_id}; use a new output directory."
            )

    if retry_failed_only:
        pending = [row for row in records
                   if (row["sample_id"] in prior
                       and prior[row["sample_id"]].get("error")
                       and attempts.get(row["sample_id"], 1) < 2)]
    else:
        pending = [row for row in records if row["sample_id"] not in prior]
    errors = sum(bool(row.get("error")) for row in prior.values())
    completed = len(prior)
    _status(status_path, condition, client.model, len(records), completed, errors,
            started=True)
    mode = "failed-call retry" if retry_failed_only else "evaluation"
    print(f"[{condition}] model={client.model} mode={mode} pending={len(pending)} "
          f"completed={completed}/{len(records)} output={output_path}", flush=True)
    if retry_failed_only and not pending:
        _status(status_path, condition, client.model, len(records), completed,
                errors, started=False)
        print(f"[{condition}] no saved failures remain eligible for a one-time retry",
              flush=True)
        return

    interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
    last_call = 0.0
    try:
        for record in pending:
            local_image = ROOT / record["image_path"]
            if not local_image.is_file():
                result = {"error": f"missing_image: {local_image}"}
                raw_response = ""
                response = {}
                duration = 0.0
            else:
                wait = interval - (time.monotonic() - last_call)
                if wait > 0:
                    time.sleep(wait)
                prompt = prompt_text(record)
                started = time.monotonic()
                try:
                    response = client.chat_completions_with_evidence(
                        record["text"], str(local_image), evidence_text(record), instructions,
                        temperature=temperature, max_tokens=max_output_tokens,
                    )
                    last_call = time.monotonic()
                    duration = round(last_call - started, 3)
                    raw_response = client.text_from_chat_response(response)
                    verdict = parse_verdict(raw_response)
                    result = {
                        "predicted_verdict": verdict,
                        "selected_skills": _selected_skills(raw_response),
                        "error": None if verdict else "unparsed_prediction",
                    }
                except Exception as exc:
                    last_call = time.monotonic()
                    duration = round(last_call - started, 3)
                    raw_response = ""
                    response = {}
                    result = {"predicted_verdict": None,
                              "selected_skills": [],
                              "error": f"{type(exc).__name__}: {exc}"}

            saved = {
                "sample_id": record["sample_id"],
                "index": record["index"],
                "attempt": attempts.get(record["sample_id"], 0) + 1,
                "condition": condition,
                "provider": "soclaas",
                "model": client.model,
                "text": record["text"],
                "image_path": record["image_path"],
                "ground_truth_coarse": record["ground_truth_coarse"],
                "verdict_subtype": record["verdict_subtype"],
                "evidence_count": len(record.get("evidence", [])),
                "evidence_hash": record.get("evidence_hash"),
                "input_hash": hashlib.sha256(
                    prompt_text(record).encode("utf-8")).hexdigest(),
                "instructions_hash": instruction_hash,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "runtime_seconds": duration,
                "raw_response": raw_response,
                "api_response": response,
                **result,
            }
            with output_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(saved, ensure_ascii=False) + "\n")
            attempts[record["sample_id"]] = saved["attempt"]
            prior[record["sample_id"]] = saved
            completed = len(prior)
            errors = sum(bool(row.get("error")) for row in prior.values())
            _status(status_path, condition, client.model, len(records), completed,
                    errors, started=True)
            status_label = saved.get("predicted_verdict") or saved.get("error")
            print(f"[{condition}] {completed}/{len(records)} {record['sample_id']} "
                  f"{status_label} ({duration}s)", flush=True)
    except KeyboardInterrupt:
        _status(status_path, condition, client.model, len(records), completed,
                errors, started=False)
        print("Interrupted. Rerun the same command to continue missing samples.",
              flush=True)
        return

    _status(status_path, condition, client.model, len(records), completed, errors,
            started=False)
    label = "retry pass complete" if retry_failed_only else "run pass complete"
    print(f"[{condition}] {label}: {completed}/{len(records)} samples recorded, "
          f"current errors={errors}", flush=True)


def summarize(output_root=OUTPUT_ROOT):
    """Write binary metrics; any saved API or parse error counts as incorrect."""
    output_root = Path(output_root)
    summary = {"conditions": {}, "paired": {}}
    rows_by_condition = {}
    labels = ("true", "false")
    for condition in ("baseline", "routed"):
        rows = _read_terminal_rows(output_root / f"{condition}.jsonl")
        rows = list(rows.values())
        rows_by_condition[condition] = {row["sample_id"]: row for row in rows}
        correct = sum(_score_row(row) for row in rows)
        per_class = {}
        f1_values = []
        for label in labels:
            tp = sum(row.get("predicted_verdict") == label
                     and row.get("ground_truth_coarse") == label for row in rows)
            fp = sum(row.get("predicted_verdict") == label
                     and row.get("ground_truth_coarse") != label for row in rows)
            fn = sum(row.get("predicted_verdict") != label
                     and row.get("ground_truth_coarse") == label for row in rows)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            f1_values.append(f1)
            per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
        summary["conditions"][condition] = {
            "n": len(rows),
            "errors_counted_incorrect": sum(not row.get("predicted_verdict")
                                             for row in rows),
            "accuracy": correct / len(rows) if rows else None,
            "macro_f1": sum(f1_values) / len(f1_values) if rows else None,
            "per_class": per_class,
        }

    baseline = rows_by_condition["baseline"]
    routed = rows_by_condition["routed"]
    paired_ids = sorted(set(baseline) & set(routed))
    wins = losses = ties = 0
    for sample_id in paired_ids:
        base_ok = _score_row(baseline[sample_id])
        route_ok = _score_row(routed[sample_id])
        if route_ok and not base_ok:
            wins += 1
        elif base_ok and not route_ok:
            losses += 1
        else:
            ties += 1
    summary["paired"] = {
        "matched_samples": len(paired_ids),
        "routed_only_correct": wins,
        "baseline_only_correct": losses,
        "both_same_correctness": ties,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# M4FC 50-sample pilot", "",
             "Saved errors and invalid outputs count as incorrect.", "",
             "| Condition | Completed | Errors | Accuracy | Macro-F1 |",
             "|---|---:|---:|---:|---:|"]
    for condition in ("baseline", "routed"):
        values = summary["conditions"][condition]
        accuracy = "-" if values["accuracy"] is None else f"{values['accuracy']:.3f}"
        macro_f1 = "-" if values["macro_f1"] is None else f"{values['macro_f1']:.3f}"
        lines.append(f"| {condition} | {values['n']} | "
                     f"{values['errors_counted_incorrect']} | {accuracy} | {macro_f1} |")
    lines += ["", "## Paired comparison", "",
              f"- Matched samples: {len(paired_ids)}",
              f"- Correct only under routed: {wins}",
              f"- Correct only under baseline: {losses}",
              f"- Same correctness: {ties}", ""]
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return summary
