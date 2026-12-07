"""Export full-cohort metrics for the current Serper presentation update."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .analyze_serper_scaling import failure_as_incorrect


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/serper_skill_scaling"
ROUTE_ROOT = RESULTS / "routed_shared_qwen38"
UNIFIED_ROOT = RESULTS / "unified_five_models"
RECOVERY_ROOT = RESULTS / "unified_prompt_v2_recovery"
CANONICAL = RESULTS / "router_full_qwen38_flash_next/input_manifest.jsonl"
OUT = RESULTS / "analysis/current_slide_results_2026-11-04"
GEMMA_PILOT = ROOT / "results/serper_model_pilots/gemma4_26b_balanced120"

MODELS = {
    "qwen3.5:9b": {
        "slug": "qwen3_5_9b",
        "baseline": RESULTS / "qwen3_5_9b/baseline.jsonl",
        "unified": [UNIFIED_ROOT / "qwen3_5_9b/unified.jsonl"],
        "routed": ROUTE_ROOT / "qwen3_5_9b/routed.jsonl",
        "display": "Qwen3.5 9B",
    },
    "qwen3-vl:32b": {
        "slug": "qwen3_vl_32b",
        "baseline": RESULTS / "qwen3_vl_32b/baseline.jsonl",
        "unified": [UNIFIED_ROOT / "qwen3_vl_32b/unified.jsonl"],
        "routed": ROUTE_ROOT / "qwen3_vl_32b/routed.jsonl",
        "display": "Qwen3-VL 32B",
    },
    "x-test-1": {
        "slug": "glm_53_flash",
        "baseline": None,
        "unified": [UNIFIED_ROOT / "glm_53_flash/unified.jsonl",
                    RECOVERY_ROOT / "glm_53_flash/unified.jsonl"],
        "routed": ROUTE_ROOT / "glm_53_flash/routed.jsonl",
        "display": "GLM 5.3 Flash (18B)",
    },
    "x-test-2": {
        "slug": "deepseek_v41_flash",
        "baseline": None,
        "unified": [UNIFIED_ROOT / "deepseek_v41_flash/unified.jsonl",
                    RECOVERY_ROOT / "deepseek_v41_flash/unified.jsonl"],
        "routed": ROUTE_ROOT / "deepseek_v41_flash_high/routed.jsonl",
        "display": "DeepSeek V4.1 Flash",
    },
    "x-test-3": {
        "slug": "qwen_38_flash_next",
        "baseline": None,
        "unified": [UNIFIED_ROOT / "qwen_38_flash_next/unified.jsonl",
                    RECOVERY_ROOT / "qwen_38_flash_next/unified.jsonl"],
        "routed": ROUTE_ROOT / "qwen_38_flash_next/routed.jsonl",
        "display": "Qwen 3.8 Flash Next",
    },
}

TASKS = {
    "binary": ("predicted_binary", "ground_truth_binary"),
    "four_way": ("predicted_class", "ground_truth_class"),
}
CLASSES = (
    "real",
    "textual_veracity_distortion",
    "visual_veracity_distortion",
    "cross_modal_consistency_distortion",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def success(row: dict) -> bool:
    return (not row.get("error") and row.get("predicted_binary") in {"Real", "Fake"}
            and row.get("predicted_class") in CLASSES)


def task_metrics(rows: list[dict], prediction: str, truth: str,
                 valid_values: set[str]) -> dict:
    """Score a task's label independently; a missing label is incorrect for that task.

    An unparsed four-way label does not erase a valid binary prediction, and
    an unparsed binary label does not erase a valid four-way prediction.
    API and other call failures remain incorrect even if a stale field exists.
    """
    scored = []
    for row in rows:
        item = dict(row)
        if item.get(prediction) in valid_values and item.get("error") in (
            None, "unparsed_prediction"
        ):
            item.pop("error", None)
        else:
            item["error"] = item.get("error") or "missing_or_invalid_task_label"
        scored.append(item)
    return failure_as_incorrect(scored, prediction, truth)


def collapse(paths: list[Path]) -> tuple[dict[str, dict], dict]:
    attempts: dict[str, list[dict]] = {}
    for path in paths:
        for row in read_jsonl(path):
            sid = str(row.get("sample_id", ""))
            if sid:
                attempts.setdefault(sid, []).append(row)
    chosen = {}
    for sid, rows in attempts.items():
        good = [row for row in rows if success(row)]
        chosen[sid] = good[-1] if good else rows[-1]
    return chosen, {str(path.relative_to(ROOT)): len(read_jsonl(path)) for path in paths}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest_rows = read_jsonl(CANONICAL)
    ids = [str(row["sample_id"]) for row in manifest_rows]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError(f"Expected 1,000 unique manifest rows, found {len(set(ids))}")
    truth = {str(row["sample_id"]): row for row in manifest_rows}

    output = {
        "schema": "current-serper-slide-results-v1",
        "created_date": "2026-11-07",
        "evaluation_cohort": {
            "rows": len(ids),
            "manifest": str(CANONICAL.relative_to(ROOT)),
            "manifest_sha256": sha256(CANONICAL),
            "labels": dict(Counter(row["ground_truth_class"] for row in manifest_rows)),
            "scoring": (
                "Score each task on all manifest rows. A missing or unparseable label is "
                "incorrect for that task; API failures are incorrect. Full-schema adherence "
                "is reported separately."
            ),
        },
        "input_alignment": {},
        "models": {},
        "retained_previous_baselines": {
            "GLM 5.3 Flash (18B)": {
                "binary_accuracy": 0.5321, "binary_macro_f1": 0.5633,
                "four_way_accuracy": 0.516, "four_way_macro_f1": 0.503,
                "source": "Existing slide table; retained as requested. Not recalculated here.",
            },
            "Qwen3.5 9B": {"source": "Computed from existing full Serper baseline JSONL."},
            "Qwen3-VL 32B": {"source": "Computed from existing full Serper baseline JSONL."},
            "DeepSeek V4.1 Flash": {"source": "No prior baseline result file found."},
            "Qwen 3.8 Flash Next": {"source": "No prior baseline result file found."},
            "Gemma 4 26B": {
                "binary_accuracy": 0.525, "binary_macro_f1": 0.545,
                "four_way_accuracy": 0.5917, "four_way_macro_f1": 0.584,
                "source": "Existing slide table; retained as a prior pilot baseline.",
            },
            "Qwen3-VL 32B pilot": {
                "binary_accuracy": 0.7417, "binary_macro_f1": 0.711,
                "four_way_accuracy": 0.5917, "four_way_macro_f1": 0.569,
                "source": "Existing model-family slide table; retained unchanged.",
            },
        },
        "router_diagnostic": {},
    }

    source_manifests = [
        RESULTS / "qwen3_5_9b/input_manifest.jsonl",
        RESULTS / "qwen3_vl_32b/input_manifest.jsonl",
        *[UNIFIED_ROOT / f"{slug}/input_manifest.jsonl" for slug in (
            "qwen3_5_9b", "qwen3_vl_32b", "glm_53_flash",
            "deepseek_v41_flash", "qwen_38_flash_next",
        )],
        *[ROUTE_ROOT / f"{slug}/input_manifest.jsonl" for slug in (
            "qwen3_5_9b", "qwen3_vl_32b", "glm_53_flash",
            "deepseek_v41_flash_high", "qwen_38_flash_next",
        )],
    ]
    for path in source_manifests:
        aligned = sum(
            1 for row in read_jsonl(path)
            if (reference := truth.get(str(row.get("sample_id"))))
            and row.get("evidence_hash") == reference.get("evidence_hash")
            and row.get("ground_truth_class") == reference.get("ground_truth_class")
        )
        output["input_alignment"][str(path.relative_to(ROOT))] = {
            "matched_rows": aligned,
            "manifest_rows": len(read_jsonl(path)),
        }

    for model, spec in MODELS.items():
        sources = {}
        conditions = {}
        if spec["baseline"]:
            conditions["baseline"], sources["baseline"] = collapse([spec["baseline"]])
        conditions["unified"], sources["unified"] = collapse(spec["unified"])
        conditions["routed"], sources["routed"] = collapse([spec["routed"]])
        entries = {}
        for condition, indexed in conditions.items():
            rows = []
            for sid in ids:
                row = dict(indexed.get(sid, {}))
                row.setdefault("sample_id", sid)
                row.setdefault("ground_truth_binary", truth[sid]["ground_truth_binary"])
                row.setdefault("ground_truth_class", truth[sid]["ground_truth_class"])
                if sid not in indexed:
                    row["error"] = "missing_output"
                rows.append(row)
            is_valid = [success(row) for row in rows]
            entry = {
                "source_rows": sources[condition],
                "manifest_coverage": len(indexed),
                "valid_outputs": sum(is_valid),
                "failures": len(rows) - sum(is_valid),
                "failure_types": dict(Counter(
                    row.get("error") or "invalid_label_or_missing_prediction"
                    for row, ok in zip(rows, is_valid) if not ok
                )),
                "metrics": {
                    task: task_metrics(
                        rows, pred, gold,
                        {"Real", "Fake"} if task == "binary" else set(CLASSES),
                    )
                    for task, (pred, gold) in TASKS.items()
                },
                "per_class_recall": {
                    label: task_metrics(
                        rows, "predicted_class", "ground_truth_class", set(CLASSES)
                    )["per_class"].get(label, {}).get("recall", 0.0)
                    for label in CLASSES
                },
            }
            entries[condition] = entry
        gains = {}
        changes_vs_unified = {}
        if "unified" in entries and "routed" in entries:
            changes_vs_unified = {
                task: {
                    metric: entries["routed"]["metrics"][task][metric]
                    - entries["unified"]["metrics"][task][metric]
                    for metric in ("accuracy", "macro_f1")
                }
                for task in TASKS
            }
        if "baseline" in entries:
            for condition in ("unified", "routed"):
                gains[condition] = {
                    task: {
                        metric: entries[condition]["metrics"][task][metric]
                        - entries["baseline"]["metrics"][task][metric]
                        for metric in ("accuracy", "macro_f1")
                    }
                    for task in TASKS
                }
        output["models"][model] = {
            "display_name": spec["display"],
            "conditions": entries,
            "gains_vs_computed_baseline": gains,
            "routed_change_vs_unified": changes_vs_unified,
            "notes": ([
                "Unified score combines the original run with its saved recovery run; failed/missing responses remain errors.",
                "Recovery used a shorter output prompt than the initial run; this is a recovery composite, not a single-prompt controlled comparison.",
            ] if len(spec["unified"]) > 1 else []),
        }

    # Reconcile the earlier Qwen3-VL 32B self-routed run with the current
    # skill bundle and shared-router run. Both runs use the same manifest,
    # labels, and stored evidence, but they do not use the same skills/router.
    previous_root = RESULTS / "qwen3_vl_32b"
    previous_qwen32 = {}
    previous_indexed = {}
    alignment_by_condition = {}
    hashes_by_condition = {}
    for condition in ("baseline", "unified", "routed"):
        path = previous_root / f"{condition}.jsonl"
        indexed, source = collapse([path])
        previous_indexed[condition] = indexed
        rows = []
        for sid in ids:
            row = dict(indexed.get(sid, {}))
            row.setdefault("sample_id", sid)
            row.setdefault("ground_truth_binary", truth[sid]["ground_truth_binary"])
            row.setdefault("ground_truth_class", truth[sid]["ground_truth_class"])
            if sid not in indexed:
                row["error"] = "missing_output"
            rows.append(row)
        previous_qwen32[condition] = {
            "source_rows": source,
            "unique_samples": len(indexed),
            "valid_outputs": sum(success(row) for row in rows),
            "metrics": {
                task: task_metrics(
                    rows, pred, gold,
                    {"Real", "Fake"} if task == "binary" else set(CLASSES),
                )
                for task, (pred, gold) in TASKS.items()
            },
        }
        raw_rows = read_jsonl(path)
        alignment_by_condition[condition] = len({
            str(row["sample_id"]) for row in raw_rows
            if str(row.get("sample_id")) in truth
            and row.get("evidence_hash") == truth[str(row["sample_id"])].get("evidence_hash")
            and row.get("ground_truth_class") == truth[str(row["sample_id"])].get("ground_truth_class")
        })
        hashes_by_condition[condition] = {
            "instructions_hashes": sorted({row.get("instructions_hash") for row in raw_rows if row.get("instructions_hash")}),
            "skill_bundle_hashes": sorted({row.get("skill_bundle_hash") for row in raw_rows if row.get("skill_bundle_hash")}),
        }
    old_route_selections = [
        row.get("selected_skills", [])
        for row in previous_indexed["routed"].values()
    ]
    current_route_rows = read_jsonl(ROUTE_ROOT / "qwen3_vl_32b/routed.jsonl")
    output["qwen32_run_reconciliation"] = {
        "previous_run": {
            "source_directory": str(previous_root.relative_to(ROOT)),
            "date": "2026-10-12",
            "routing_design": "Qwen3-VL 32B selected and executed its specialist skills in one call.",
            "conditions": previous_qwen32,
            "hashes": hashes_by_condition,
            "manifest_evidence_label_aligned_rows": alignment_by_condition,
            "all_three_selected_rate": sum(len(route) == 3 for route in old_route_selections) / len(old_route_selections),
            "cross_modal_selected_rate": sum(
                "Check_cross_modal_consistency" in route for route in old_route_selections
            ) / len(old_route_selections),
        },
        "current_run": {
            "source_baseline": str((previous_root / "baseline.jsonl").relative_to(ROOT)),
            "source_unified": str((UNIFIED_ROOT / "qwen3_vl_32b/unified.jsonl").relative_to(ROOT)),
            "source_routed": str((ROUTE_ROOT / "qwen3_vl_32b/routed.jsonl").relative_to(ROOT)),
            "routing_design": "x-test-3 selected skills; Qwen3-VL 32B executed the selected skills.",
            "router_model": "x-test-3",
            "conditions": output["models"]["qwen3-vl:32b"]["conditions"],
            "unified_skill_bundle_hashes": sorted({
                row.get("skill_bundle_hash")
                for row in read_jsonl(UNIFIED_ROOT / "qwen3_vl_32b/unified.jsonl")
                if row.get("skill_bundle_hash")
            }),
            "routed_executor_prompt_hashes": sorted({
                row.get("executor_prompt_hash") for row in current_route_rows
                if row.get("executor_prompt_hash")
            }),
        },
        "same_manifest_and_evidence": all(
            count == len(ids) for count in alignment_by_condition.values()
        ),
        "comparison_note": (
            "The earlier and current runs use the same sample IDs, labels, and evidence. "
            "The skill bundle changed, and the routed architecture changed from model-selected "
            "routes to a separate x-test-3 router. Score changes cannot be attributed to one "
            "of those changes alone."
        ),
    }

    gemma_manifest = read_jsonl(GEMMA_PILOT / "input_manifest.jsonl")
    gemma_ids = [str(row["sample_id"]) for row in gemma_manifest]
    gemma_truth = {str(row["sample_id"]): row for row in gemma_manifest}
    gemma_conditions = {}
    for condition in ("baseline", "unified", "routed"):
        path = GEMMA_PILOT / f"{condition}.jsonl"
        indexed, source = collapse([path])
        rows = []
        for sid in gemma_ids:
            row = dict(indexed.get(sid, {}))
            row.setdefault("sample_id", sid)
            row.setdefault("ground_truth_binary", gemma_truth[sid]["ground_truth_binary"])
            row.setdefault("ground_truth_class", gemma_truth[sid]["ground_truth_class"])
            if sid not in indexed:
                row["error"] = "missing_output"
            rows.append(row)
        gemma_conditions[condition] = {
            "source_rows": source,
            "valid_outputs": sum(success(row) for row in rows),
            "failures": len(rows) - sum(success(row) for row in rows),
            "metrics": {
                task: task_metrics(
                    rows, pred, gold,
                    {"Real", "Fake"} if task == "binary" else set(CLASSES),
                )
                for task, (pred, gold) in TASKS.items()
            },
        }
    output["gemma_balanced_pilot"] = {
        "model": "Gemma 4 26B",
        "source_directory": str(GEMMA_PILOT.relative_to(ROOT)),
        "cohort_rows": len(gemma_ids),
        "evidence_snapshot_sha256": json.loads(
            (GEMMA_PILOT / "experiment_config.json").read_text(encoding="utf-8")
        )["evidence_sha256"],
        "interpretation": "Separate balanced pilot; do not compare absolute scores directly with the full current cohort.",
        "conditions": gemma_conditions,
    }

    router_dir = RESULTS / "router_benchmark_50_parallel_v2"
    router_manifest = read_jsonl(router_dir / "input_manifest.jsonl")
    router_specs = [
        ("qwen3-vl:32b", "qwen3_vl_32b.jsonl", "Qwen3-VL 32B"),
        ("x-test-1", "x_test_1.jsonl", "GLM 5.3 Flash"),
        ("x-test-2", "x_test_2.jsonl", "DeepSeek V4.1 Flash"),
        ("x-test-3", "x_test_3.jsonl", "Qwen 3.8 Flash Next"),
    ]
    class_target = {
        "textual_veracity_distortion": "Check_textual_factuality",
        "visual_veracity_distortion": "Check_visual_manipulation",
        "cross_modal_consistency_distortion": "Check_cross_modal_consistency",
    }
    router_results = {}
    for model, filename, display in router_specs:
        routes, _ = collapse([router_dir / filename])
        valid_rows = [routes.get(str(row["sample_id"])) for row in router_manifest]
        valid_rows = [row for row in valid_rows if row and row.get("route")]
        route_lists = [row["route"].get("selected_skills", []) for row in valid_rows]
        cover = {}
        for label, skill in class_target.items():
            group = [row for row in router_manifest if row["ground_truth_class"] == label]
            cover[label] = sum(
                skill in ((routes.get(str(row["sample_id"])) or {}).get("route") or {}).get(
                    "selected_skills", []
                ) for row in group
            ) / len(group) if group else None
        noncross = [row for row in router_manifest
                    if row["ground_truth_class"] != "cross_modal_consistency_distortion"]
        cross_on_noncross = sum(
            "Check_cross_modal_consistency" in
            (((routes.get(str(row["sample_id"])) or {}).get("route") or {}).get(
                "selected_skills", []
            )) for row in noncross
        ) / len(noncross)
        router_results[model] = {
            "display_name": display,
            "valid_routes": len(valid_rows),
            "sample_size": len(router_manifest),
            "mean_specialists_selected": sum(map(len, route_lists)) / len(route_lists),
            "all_three_rate": sum(len(items) == 3 for items in route_lists) / len(route_lists),
            "cross_modal_selected_rate": sum(
                "Check_cross_modal_consistency" in items for items in route_lists
            ) / len(route_lists),
            "cross_modal_selected_on_non_cross_modal_rate": cross_on_noncross,
            "target_specialist_coverage": cover,
            "overall_distortion_target_coverage": sum(cover.values()) / len(cover),
        }
    output["router_diagnostic"] = {
        "source": str((router_dir / "analysis.md").relative_to(ROOT)),
        "sample_size": len(router_manifest),
        "interpretation": "Stratified diagnostic subset; not a full-benchmark estimate. Ground-truth class is only a proxy for target-specialist coverage.",
        "models": router_results,
    }
    full_route_rows = read_jsonl(RESULTS / "router_full_qwen38_flash_next/x_test_3.jsonl")
    full_route_index = {}
    for row in full_route_rows:
        sid = str(row.get("sample_id", ""))
        if sid and row.get("route") and not row.get("error_kind"):
            full_route_index[sid] = row
    full_target_coverage = {}
    for label, skill in class_target.items():
        group = [row for row in manifest_rows if row["ground_truth_class"] == label]
        full_target_coverage[label] = sum(
            skill in (full_route_index.get(str(row["sample_id"]), {}).get("route") or {})
            .get("selected_skills", []) for row in group
        ) / len(group)
    all_full_routes = [full_route_index[sid] for sid in ids if sid in full_route_index]
    skill_selection_rates = {
        skill: sum(
            skill in (row.get("route") or {}).get("selected_skills", [])
            for row in all_full_routes
        ) / len(all_full_routes)
        for skill in class_target.values()
    }
    all_three_rate = sum(
        len((row.get("route") or {}).get("selected_skills", [])) == 3
        for row in all_full_routes
    ) / len(all_full_routes)
    noncross_full = [row for row in manifest_rows
                     if row["ground_truth_class"] != "cross_modal_consistency_distortion"]
    cross_on_noncross_full = sum(
        "Check_cross_modal_consistency" in
        (full_route_index.get(str(row["sample_id"]), {}).get("route") or {})
        .get("selected_skills", []) for row in noncross_full
    ) / len(noncross_full)
    output["full_run_router"] = {
        "model": "Qwen 3.8 Flash Next",
        "valid_routes": len(all_full_routes),
        "cross_modal_selected_rate": sum(
            "Check_cross_modal_consistency" in row["route"].get("selected_skills", [])
            for row in all_full_routes
        ) / len(all_full_routes),
        "cross_modal_selected_on_non_cross_modal_rate": cross_on_noncross_full,
        "skill_selection_rates": skill_selection_rates,
        "all_three_rate": all_three_rate,
        "target_specialist_coverage": full_target_coverage,
        "overall_distortion_target_coverage": sum(full_target_coverage.values()) / len(
            full_target_coverage
        ),
    }
    output["interpretive_highlights"] = {
        "best_matched_baseline_result": {
            "model": "Qwen3-VL 32B",
            "condition": "routed",
            "basis": "Strong clean routed result with an evidence-matched full-run baseline.",
            "gains_vs_baseline": output["models"]["qwen3-vl:32b"][
                "gains_vs_computed_baseline"]["routed"],
        },
        "highest_routed_four_way_accuracy": {
            "model": "Qwen 3.8 Flash Next",
            "accuracy": output["models"]["x-test-3"]["conditions"]["routed"][
                "metrics"]["four_way"]["accuracy"],
            "macro_f1": output["models"]["x-test-3"]["conditions"]["routed"][
                "metrics"]["four_way"]["macro_f1"],
            "comparison_limit": "No prior baseline output file was found for this model.",
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / "metrics.json"
    json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    md_path = OUT / "metrics.md"
    md_path.write_text(render_markdown(output), encoding="utf-8")
    print(f"Wrote {json_path.relative_to(ROOT)}")
    print(f"Wrote {md_path.relative_to(ROOT)}")


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_markdown(data: dict) -> str:
    lines = [
        "# Current Serper slide metrics",
        "",
        "Metrics use the full evaluation manifest. A missing or unparseable label counts as incorrect for that task; API failures count as incorrect. A valid binary label still counts for binary scoring if the four-way label is missing. Full-format compliance is reported separately.",
        "Unified recovery rows are combined with the original run; the recovered subset used a shorter prompt.",
        "",
        "| Model | Condition | Valid | Failures | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in data["models"].values():
        for condition in ("baseline", "unified", "routed"):
            entry = model["conditions"].get(condition)
            if not entry:
                lines.append(f"| {model['display_name']} | {condition.title()} | — | — | — | — | — | — |")
                continue
            binary = entry["metrics"]["binary"]
            four = entry["metrics"]["four_way"]
            lines.append(
                f"| {model['display_name']} | {condition.title()} | {entry['valid_outputs']} | "
                f"{entry['failures']} | {pct(binary['accuracy'])} | {pct(binary['macro_f1'])} | "
                f"{pct(four['accuracy'])} | {pct(four['macro_f1'])} |"
            )
    gemma = data["gemma_balanced_pilot"]
    lines += ["", "## Gemma 4 26B balanced pilot", "",
              gemma["interpretation"], "",
              "| Condition | Valid | Failures | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for condition in ("baseline", "unified", "routed"):
        entry = gemma["conditions"][condition]
        binary, four = entry["metrics"]["binary"], entry["metrics"]["four_way"]
        lines.append(
            f"| {condition.title()} | {entry['valid_outputs']} | {entry['failures']} | "
            f"{pct(binary['accuracy'])} | {pct(binary['macro_f1'])} | "
            f"{pct(four['accuracy'])} | {pct(four['macro_f1'])} |"
        )
    lines += ["", "## Existing baseline values retained in the deck", "",
              "| Model | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 | Source note |",
              "|---|---:|---:|---:|---:|---|"]
    for name, entry in data["retained_previous_baselines"].items():
        if "binary_accuracy" not in entry:
            continue
        lines.append(
            f"| {name} | {pct(entry['binary_accuracy'])} | {pct(entry['binary_macro_f1'])} | "
            f"{pct(entry['four_way_accuracy'])} | {pct(entry['four_way_macro_f1'])} | "
            f"{entry['source']} |"
        )
    lines += ["", "## Skill changes vs baseline where a full baseline file exists", "",
              "| Model | Condition | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for model in data["models"].values():
        for condition, tasks in model["gains_vs_computed_baseline"].items():
            lines.append(
                f"| {model['display_name']} | {condition.title()} | "
                f"{tasks['binary']['accuracy']*100:+.2f} pp | "
                f"{tasks['binary']['macro_f1']*100:+.2f} pp | "
                f"{tasks['four_way']['accuracy']*100:+.2f} pp | "
                f"{tasks['four_way']['macro_f1']*100:+.2f} pp |"
            )
    lines += ["", "## Routed versus unified", "",
              "| Model | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 |",
              "|---|---:|---:|---:|---:|"]
    for model in data["models"].values():
        changes = model["routed_change_vs_unified"]
        lines.append(
            f"| {model['display_name']} | {changes['binary']['accuracy']*100:+.2f} pp | "
            f"{changes['binary']['macro_f1']*100:+.2f} pp | "
            f"{changes['four_way']['accuracy']*100:+.2f} pp | "
            f"{changes['four_way']['macro_f1']*100:+.2f} pp |"
        )
    lines += ["", "## Router diagnostic", "",
              data["router_diagnostic"]["interpretation"], "",
              "| Router | Target coverage | Cross-modal selected on non-cross-modal cases | Mean specialists | All three selected |",
              "|---|---:|---:|---:|---:|"]
    for entry in data["router_diagnostic"]["models"].values():
        lines.append(
            f"| {entry['display_name']} | {pct(entry['overall_distortion_target_coverage'])} | "
            f"{pct(entry['cross_modal_selected_on_non_cross_modal_rate'])} | "
            f"{entry['mean_specialists_selected']:.2f} | {pct(entry['all_three_rate'])} |"
        )
    full = data["full_run_router"]
    lines += ["", "## Full-run shared router", "",
              f"Valid routes: {full['valid_routes']}. Cross-modal selected: "
              f"{pct(full['cross_modal_selected_rate'])} overall and "
              f"{pct(full['cross_modal_selected_on_non_cross_modal_rate'])} on non-cross-modal cases.",
              "Target specialist coverage by distortion:"]
    for label, value in full["target_specialist_coverage"].items():
        lines.append(f"- {label}: {pct(value)}")
    qwen32_old = data["qwen32_run_reconciliation"]
    lines += ["", "## Qwen3-VL 32B run reconciliation", "",
              qwen32_old["comparison_note"], "",
              "| Run | Condition | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for run_name, run in (("Earlier skill/router", qwen32_old["previous_run"]),
                          ("Current", qwen32_old["current_run"])):
        for condition in ("baseline", "unified", "routed"):
            entry = run["conditions"].get(condition)
            if not entry:
                continue
            binary, four = entry["metrics"]["binary"], entry["metrics"]["four_way"]
            lines.append(
                f"| {run_name} | {condition.title()} | {pct(binary['accuracy'])} | "
                f"{pct(binary['macro_f1'])} | {pct(four['accuracy'])} | {pct(four['macro_f1'])} |"
            )
    lines += ["", "Earlier-run manifest/evidence/label matches by condition: "
              + ", ".join(f"{k}: {v}" for k, v in qwen32_old["previous_run"]["manifest_evidence_label_aligned_rows"].items()),
              "", "Route-selection comparison:",
              f"- Earlier Qwen3-VL self-routing selected all three specialists on {pct(qwen32_old['previous_run']['all_three_selected_rate'])} of inputs and selected cross-modal on {pct(qwen32_old['previous_run']['cross_modal_selected_rate'])}.",
              f"- Current x-test-3 routing selected all three on {pct(full['all_three_rate'])} and selected cross-modal on {pct(full['cross_modal_selected_rate'])}.",
              "", "Current full-run route selection rates (overlapping selections):"]
    for skill, value in full["skill_selection_rates"].items():
        lines.append(f"- {skill}: {pct(value)}")
    lines.append(f"- All three skills selected: {pct(full['all_three_rate'])}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
