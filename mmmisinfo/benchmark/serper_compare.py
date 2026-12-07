"""Compare skill gains for 9B and 32B on identical, parsed Serper-evidence rows."""

import argparse
import json
from pathlib import Path

from .compare import _metrics, compare_conditions, read_rows
from .prompts import CONDITIONS
from .serper_experiment import MODELS


def compare_models(output_root: Path, expected: int = 1000) -> dict:
    rows = {
        model: {
            condition: read_rows(output_root / slug / f"{condition}.jsonl")
            for condition in CONDITIONS
        }
        for model, slug in MODELS.items()
    }
    for model, conditions in rows.items():
        for condition, items in conditions.items():
            if len(items) != expected:
                raise ValueError(f"{model} {condition}: expected {expected} rows, found {len(items)}")
            for sample_id, row in items.items():
                if row.get("model") != model or row.get("condition") != condition:
                    raise ValueError(f"Wrong model or condition in {model} {condition}: {sample_id}")

    all_rows = [items for conditions in rows.values() for items in conditions.values()]
    common = set.intersection(*(set(items) for items in all_rows))
    if len(common) != expected:
        raise ValueError(f"Only {len(common)} sample IDs are common to all six conditions")
    for sample_id in common:
        if len({items[sample_id].get("evidence_hash") for items in all_rows}) != 1:
            raise ValueError(f"Evidence mismatch across models or conditions: {sample_id}")
        if len({items[sample_id].get("skill_bundle_hash") for items in all_rows}) != 1:
            raise ValueError(f"Skill-bundle mismatch across runs: {sample_id}")
        for field in ("ground_truth_binary", "ground_truth_class", "text", "image_path"):
            if len({items[sample_id].get(field) for items in all_rows}) != 1:
                raise ValueError(f"{field} mismatch across runs: {sample_id}")

    coverage = {
        model: {
            condition: {
                "rows": len(items),
                "parsed": sum(bool(not row.get("error") and row.get("predicted_binary")
                                   and row.get("predicted_class")) for row in items.values()),
                "unparsed": sum(row.get("error") == "unparsed_prediction"
                                for row in items.values()),
                "api_or_runtime_errors": sum(row.get("error") not in (None, "unparsed_prediction")
                                             for row in items.values()),
            }
            for condition, items in conditions.items()
        }
        for model, conditions in rows.items()
    }
    within_model = {model: compare_conditions(conditions)
                    for model, conditions in rows.items()}

    six_way = {}
    for task, prediction, truth in (
        ("binary", "predicted_binary", "ground_truth_binary"),
        ("four_way", "predicted_class", "ground_truth_class"),
    ):
        eligible = sorted(sample_id for sample_id in common if all(
            not items[sample_id].get("error") and items[sample_id].get(prediction)
            and items[sample_id].get(truth) for items in all_rows))
        metrics = {
            model: {
                condition: _metrics([items[sample_id] for sample_id in eligible],
                                    prediction, truth)
                for condition, items in conditions.items()
            }
            for model, conditions in rows.items()
        }
        gains = {
            model: {
                condition: {
                    "accuracy": metrics[model][condition]["accuracy"]
                                - metrics[model]["baseline"]["accuracy"],
                    "macro_f1": metrics[model][condition]["macro_f1"]
                                - metrics[model]["baseline"]["macro_f1"],
                }
                for condition in ("unified", "routed")
            }
            for model in MODELS
        } if eligible else {}
        models = list(MODELS)
        gain_difference = {
            condition: {
                metric: gains[models[1]][condition][metric] - gains[models[0]][condition][metric]
                for metric in ("accuracy", "macro_f1")
            }
            for condition in ("unified", "routed")
        } if eligible else {}
        six_way[task] = {
            "same_six_way_complete_rows": len(eligible),
            "metrics": metrics,
            "skill_gain_vs_own_baseline": gains,
            "difference_in_skill_gain_32b_minus_9b": gain_difference,
        }

    return {
        "schema": "serper-skill-scaling-comparison-v1",
        "expected_rows": expected,
        "models": list(MODELS),
        "conditions": list(CONDITIONS),
        "coverage": coverage,
        "within_model_paired": within_model,
        "same_rows_across_six_runs": six_way,
        "caveat": "The two checkpoints differ in architecture/training as well as parameter count; this is not a size-only causal comparison.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("results/serper_skill_scaling"))
    parser.add_argument("--expected", type=int, default=1000)
    args = parser.parse_args()
    result = compare_models(args.output_root, args.expected)
    destination = args.output_root / "comparison.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Saved {destination}")
    for task, report in result["same_rows_across_six_runs"].items():
        print(f"{task}: {report['same_six_way_complete_rows']} six-way complete rows")


if __name__ == "__main__":
    main()
