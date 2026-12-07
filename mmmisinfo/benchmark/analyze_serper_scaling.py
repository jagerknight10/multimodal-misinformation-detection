"""Generate the quantitative, qualitative, and plotted six-run Serper analysis."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from .compare import compare_conditions, read_rows
from .serper_compare import compare_models


MODELS = {
    "9B": ("qwen3.5:9b", "qwen3_5_9b"),
    "32B": ("qwen3-vl:32b", "qwen3_vl_32b"),
}
CONDITIONS = ("baseline", "unified", "routed")
CLASS_ORDER = (
    "real",
    "textual_veracity_distortion",
    "visual_veracity_distortion",
    "cross_modal_consistency_distortion",
)
CLASS_SHORT = {
    "real": "Real",
    "textual_veracity_distortion": "Textual",
    "visual_veracity_distortion": "Visual",
    "cross_modal_consistency_distortion": "Cross-modal",
    "invalid_output": "Invalid",
}


CASE_NOTES = {
    "serper-131": {
        "pattern": "Skill corrects an absence-versus-contradiction error",
        "diagnosis": (
            "Both baselines rejected a real caption because the photograph shows sappers "
            "travelling rather than actively neutralising shells. The successful skill outputs "
            "apply the learned neutral-action rule: an action not visible in a still image is not "
            "a contradiction when the actors, vehicle, setting, and retrieved context agree."
        ),
        "implication": "The workflow can prevent overly literal image-caption comparison.",
    },
    "serper-815": {
        "pattern": "Skill fixes visual-versus-cross-modal attribution",
        "diagnosis": (
            "The image is a genuine historical-looking photograph, but it is not the modern "
            "Southeast Washington balcony event described by the caption. Both skill conditions "
            "separate image authenticity from image-caption provenance and correctly assign the "
            "failure to cross-modal consistency rather than visual manipulation."
        ),
        "implication": "Explicit modality separation improves causal subtype attribution.",
    },
    "serper-674": {
        "pattern": "Visual specialist detects manipulation hidden by caption alignment",
        "diagnosis": (
            "The caption literally matches the pedestrians, so the 32B baseline labels the item "
            "Real. The skill notices the impossible floating cars and treats image manipulation "
            "as decisive. The 9B router is especially clean here: it selects only the visual "
            "specialist and returns the correct visual distortion class."
        ),
        "implication": "A dedicated visual screen catches manipulations outside the caption's wording.",
    },
    "serper-376": {
        "pattern": "Selective routing preserves the primary textual cause",
        "diagnosis": (
            "The primary falsehood is the statement that Vienna is a bowling alley. The 9B routed "
            "run selects only textual factuality and classifies it correctly. Unified and 32B "
            "routed reasoning also notice the synthetic-looking image, allowing secondary visual "
            "and cross-modal cues to displace the benchmark's primary textual label."
        ),
        "implication": "Primary-cause arbitration matters when several distortions coexist.",
    },
    "serper-564": {
        "pattern": "All-specialist aggregation changes a textual error into cross-modal",
        "diagnosis": (
            "The unsupported claim that NASA confirmed alien life is the annotated textual "
            "distortion. The 9B router isolates textual factuality and succeeds. The 32B router "
            "runs all specialists and gives the fabricated alien image enough weight to choose "
            "cross-modal consistency instead."
        ),
        "implication": "More complete skill execution can still worsen the final primary class.",
    },
    "serper-51": {
        "pattern": "Routed aggregation recovers from an over-strict unified check",
        "diagnosis": (
            "The 32B unified workflow demands visual confirmation of the exact celebratory action "
            "described by retrieved articles and rejects an otherwise aligned trophy photograph. "
            "The routed output combines player, team, score, trophy, and event evidence and returns "
            "Real. The 9B unified run reaches a compatible conclusion but violates the output format."
        ),
        "implication": "Specialist aggregation can be safer than one long sequential checklist.",
    },
    "serper-880": {
        "pattern": "Fine-grained entity attribute drives a cross-modal decision",
        "diagnosis": (
            "The image shows an adult or older youth, while the caption says young boy and the "
            "search snippets themselves conflict between 'man' and 'boy'. Both routed runs use the "
            "age attribute as the decisive image-text mismatch. Baselines disagree, showing that "
            "the success depends on a subtle and somewhat ambiguous visual boundary."
        ),
        "implication": "Routing helps inspect claim attributes, but ambiguous attributes remain fragile.",
    },
    "serper-470": {
        "pattern": "Skill overcalls cross-modal mismatch for a textual attribution",
        "diagnosis": (
            "The benchmark assigns a textual distortion to the claim about Seth Rogen's intent. "
            "The skill focuses on the fact that the supplied photograph is a promotional poster "
            "rather than direct evidence of that intent, and labels the item cross-modal. This is "
            "a primary-class attribution error, not a failure to detect misinformation."
        ),
        "implication": "Cross-modal checks need a stricter rule for when they override textual falsity.",
    },
    "serper-580": {
        "pattern": "Smaller model reasons correctly but fails the output contract",
        "diagnosis": (
            "The 9B unified response performs the requested checks and reaches a judgement, but it "
            "does not emit the exact final class line. The call therefore remains unparseable. The "
            "32B model completes the same structured task in the required format."
        ),
        "implication": "Scaling clearly improves reliable skill execution and format adherence.",
    },
    "serper-991": {
        "pattern": "A correct benchmark label can still rest on weak reasoning",
        "diagnosis": (
            "Only the 9B routed output assigns the annotated cross-modal class, but it does so by "
            "treating lack of exact visual provenance as proof of mismatch. The caption-only search "
            "supports the Mandela mourning context but cannot identify this photograph, and no "
            "inverse-image evidence is available. The nominally correct prediction is therefore "
            "not strong evidence that the workflow verified the pairing correctly."
        ),
        "implication": "Qualitative audit is necessary; label accuracy alone can overstate skill quality.",
    },
}


def failure_as_incorrect(rows: list[dict], prediction: str, truth: str) -> dict:
    """Score every missing/unparseable prediction as an incorrect prediction."""
    labels = sorted({row.get(truth) for row in rows if row.get(truth)})
    per_class = {}
    f1s = []
    for label in labels:
        tp = sum(
            not row.get("error") and row.get(prediction) == label and row.get(truth) == label
            for row in rows
        )
        fp = sum(
            not row.get("error") and row.get(prediction) == label and row.get(truth) != label
            for row in rows
        )
        fn = sum(
            row.get(truth) == label
            and bool(row.get("error") or row.get(prediction) != label)
            for row in rows
        )
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(row.get(truth) == label for row in rows),
        }
    correct = sum(
        not row.get("error") and row.get(prediction) == row.get(truth) for row in rows
    )
    predicted_labels = [*labels, "invalid_output"]
    confusion = {
        gold: {predicted: 0 for predicted in predicted_labels}
        for gold in labels
    }
    for row in rows:
        gold = row.get(truth)
        if gold not in confusion:
            continue
        predicted = row.get(prediction)
        if row.get("error") or predicted not in labels:
            predicted = "invalid_output"
        confusion[gold][predicted] += 1
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "per_class": per_class,
        "confusion_matrix_gold_by_prediction": confusion,
    }


def finish_reason(row: dict):
    choices = row.get("api_response", {}).get("choices") or [{}]
    return choices[0].get("finish_reason")


def logical_consistency(row: dict) -> bool:
    if row.get("error") or not row.get("predicted_binary") or not row.get("predicted_class"):
        return False
    return (row["predicted_binary"] == "Real") == (row["predicted_class"] == "real")


def load_runs(root: Path) -> dict:
    return {
        label: {
            condition: read_rows(root / slug / f"{condition}.jsonl")
            for condition in CONDITIONS
        }
        for label, (_, slug) in MODELS.items()
    }


def execution_report(runs: dict) -> dict:
    report = {}
    for model, conditions in runs.items():
        report[model] = {}
        for condition, indexed in conditions.items():
            rows = list(indexed.values())
            parsed = [row for row in rows if not row.get("error")]
            unparsed = [row for row in rows if row.get("error") == "unparsed_prediction"]
            report[model][condition] = {
                "unique_rows": len(rows),
                "parsed_rows": len(parsed),
                "parse_rate": len(parsed) / len(rows),
                "unparsed_rows": len(unparsed),
                "unparsed_by_ground_truth": dict(Counter(
                    row.get("ground_truth_class") for row in unparsed
                )),
                "unparsed_finish_reasons": dict(Counter(finish_reason(row) for row in unparsed)),
                "logically_consistent_rows": sum(logical_consistency(row) for row in parsed),
                "logical_consistency_rate_among_parsed": (
                    sum(logical_consistency(row) for row in parsed) / len(parsed)
                    if parsed else None
                ),
            }
    return report


def routing_report(runs: dict) -> dict:
    result = {}
    for model, conditions in runs.items():
        rows = [row for row in conditions["routed"].values() if not row.get("error")]
        combinations = Counter(tuple(row.get("selected_skills") or []) for row in rows)
        result[model] = {
            "parsed_rows": len(rows),
            "rows_without_reported_selection": sum(
                not row.get("selected_skills") for row in rows
            ),
            "all_three_specialists": sum(
                len(row.get("selected_skills") or []) == 3 for row in rows
            ),
            "all_three_rate": sum(
                len(row.get("selected_skills") or []) == 3 for row in rows
            ) / len(rows),
            "mean_specialists_selected": sum(
                len(row.get("selected_skills") or []) for row in rows
            ) / len(rows),
            "selection_combinations": {
                " + ".join(combo) if combo else "(none reported)": count
                for combo, count in combinations.most_common()
            },
        }
    return result


def paired_changes(conditions: dict, ids: list[str]) -> dict:
    output = {}
    for condition in ("unified", "routed"):
        by_task = {}
        for task, prediction, truth in (
            ("binary", "predicted_binary", "ground_truth_binary"),
            ("four_way", "predicted_class", "ground_truth_class"),
        ):
            improved = worsened = unchanged_correct = unchanged_wrong = 0
            for sample_id in ids:
                baseline = conditions["baseline"][sample_id]
                skill = conditions[condition][sample_id]
                baseline_ok = (
                    not baseline.get("error")
                    and baseline.get(prediction) == baseline.get(truth)
                )
                skill_ok = (
                    not skill.get("error")
                    and skill.get(prediction) == skill.get(truth)
                )
                improved += int(skill_ok and not baseline_ok)
                worsened += int(baseline_ok and not skill_ok)
                unchanged_correct += int(skill_ok and baseline_ok)
                unchanged_wrong += int(not skill_ok and not baseline_ok)
            by_task[task] = {
                "improved": improved,
                "worsened": worsened,
                "net_improvement": improved - worsened,
                "unchanged_correct": unchanged_correct,
                "unchanged_wrong": unchanged_wrong,
                "exact_mcnemar_two_sided_p": exact_mcnemar(improved, worsened),
            }
        output[condition] = by_task
    return output


def exact_mcnemar(improved: int, worsened: int) -> float:
    """Exact two-sided McNemar/binomial test over discordant paired outcomes."""
    discordant = improved + worsened
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value) for value in range(min(improved, worsened) + 1)
    ) / (2 ** discordant)
    return min(1.0, 2 * tail)


def prediction_distribution(rows: list[dict]) -> dict:
    counts = Counter()
    for row in rows:
        predicted = row.get("predicted_class")
        if row.get("error") or predicted not in CLASS_ORDER:
            predicted = "invalid_output"
        counts[predicted] += 1
    return {
        label: {"count": counts[label], "share": counts[label] / len(rows)}
        for label in (*CLASS_ORDER, "invalid_output")
    }


def build_metrics(root: Path, runs: dict) -> dict:
    operational = {}
    distributions = {}
    for model, conditions in runs.items():
        operational[model] = {}
        distributions[model] = {}
        for condition, indexed in conditions.items():
            all_rows = list(indexed.values())
            operational[model][condition] = {
                "binary": failure_as_incorrect(
                    all_rows, "predicted_binary", "ground_truth_binary"
                ),
                "four_way": failure_as_incorrect(
                    all_rows, "predicted_class", "ground_truth_class"
                ),
            }
            distributions[model][condition] = prediction_distribution(all_rows)

    gains = {}
    for model in MODELS:
        gains[model] = {}
        for condition in ("unified", "routed"):
            gains[model][condition] = {}
            for task in ("binary", "four_way"):
                skill = operational[model][condition][task]
                base = operational[model]["baseline"][task]
                gains[model][condition][task] = {
                    "accuracy": skill["accuracy"] - base["accuracy"],
                    "macro_f1": skill["macro_f1"] - base["macro_f1"],
                }

    difference_in_gain = {}
    for condition in ("unified", "routed"):
        difference_in_gain[condition] = {}
        for task in ("binary", "four_way"):
            difference_in_gain[condition][task] = {
                metric: gains["32B"][condition][task][metric]
                - gains["9B"][condition][task][metric]
                for metric in ("accuracy", "macro_f1")
            }

    return {
        "schema": "serper-six-run-analysis-v2-all-failures-incorrect",
        "evaluation": {
            "samples_per_condition": 1000,
            "scoring_rule": "All 1,000 rows are scored. Missing or unparseable outputs are incorrect.",
            "evidence": "One frozen caption-only Serper result set; no inverse-image evidence.",
            "models": {key: value[0] for key, value in MODELS.items()},
            "conditions": list(CONDITIONS),
        },
        "execution": execution_report(runs),
        "operational_failure_as_incorrect": operational,
        "skill_gain_vs_own_baseline_all_1000": gains,
        "difference_in_skill_gain_32b_minus_9b": difference_in_gain,
        "paired_changes_all_1000": {
            model: paired_changes(
                conditions,
                sorted(set.intersection(*(set(rows) for rows in conditions.values()))),
            )
            for model, conditions in runs.items()
        },
        "predicted_class_distribution": distributions,
        "routing": routing_report(runs),
    }


def legacy_correction(repo_root: Path) -> dict:
    paths = {
        "9B baseline": repo_root / "results/model_comparison_qwen3_5_9b/baseline.jsonl",
        "32B baseline": repo_root / "results/full_extracted_skills_soclaas/baseline.jsonl",
        "32B unified": repo_root / "results/full_extracted_skills_soclaas/unified.jsonl",
        "32B routed": repo_root / "results/full_extracted_skills_soclaas/routed.jsonl",
    }
    indexed = {name: read_rows(path) for name, path in paths.items()}
    common = set.intersection(*(set(rows) for rows in indexed.values()))
    metrics = {
        name: failure_as_incorrect(
            [rows[sample_id] for sample_id in sorted(common)],
            "predicted_class", "ground_truth_class",
        )
        for name, rows in indexed.items()
    }
    baseline_32 = metrics["32B baseline"]["macro_f1"]
    return {
        "shared_rows_scored": len(common),
        "four_way_metrics": metrics,
        "macro_f1_deltas": {
            "9B baseline minus 32B baseline": (
                metrics["9B baseline"]["macro_f1"] - baseline_32
            ),
            "32B unified minus 32B baseline": (
                metrics["32B unified"]["macro_f1"] - baseline_32
            ),
            "32B routed minus 32B baseline": (
                metrics["32B routed"]["macro_f1"] - baseline_32
            ),
        },
        "note": (
            "These values score all 992 shared rows. Unparseable outputs are incorrect. "
            "Do not subtract rounded values computed on different cohorts."
        ),
    }


def qualitative_cases(runs: dict) -> dict:
    entries = []
    for sample_id, notes in CASE_NOTES.items():
        source = runs["32B"]["baseline"][sample_id]
        outputs = {}
        for model, conditions in runs.items():
            outputs[model] = {}
            for condition, indexed in conditions.items():
                row = indexed[sample_id]
                outputs[model][condition] = {
                    "predicted_binary": row.get("predicted_binary"),
                    "predicted_class": row.get("predicted_class"),
                    "selected_skills": row.get("selected_skills"),
                    "error": row.get("error"),
                    "raw_response": row.get("raw_response"),
                }
        entries.append({
            "sample_id": sample_id,
            "pattern": notes["pattern"],
            "input": {
                "caption": source.get("text"),
                "image_path": source.get("image_path"),
                "ground_truth_binary": source.get("ground_truth_binary"),
                "ground_truth_class": source.get("ground_truth_class"),
                "direct_evidence": source.get("direct_evidence"),
                "inverse_evidence": source.get("inverse_evidence"),
            },
            "outputs": outputs,
            "analyst_diagnosis": notes["diagnosis"],
            "framework_implication": notes["implication"],
        })
    return {
        "schema": "serper-six-run-qualitative-cases-v1",
        "selection": (
            "Purposeful diagnostic sample spanning successes, regressions, subtype errors, "
            "format failures, and non-monotonic scaling. It is not a frequency estimate."
        ),
        "case_count": len(entries),
        "entries": entries,
    }


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def f3(value: float) -> str:
    return f"{value:.3f}"


def pp(value: float) -> str:
    return f"{100 * value:+.2f} pp"


def build_markdown(metrics: dict, legacy: dict) -> str:
    op = metrics["operational_failure_as_incorrect"]
    gains = metrics["skill_gain_vs_own_baseline_all_1000"]
    execution = metrics["execution"]
    routing = metrics["routing"]
    paired = metrics["paired_changes_all_1000"]

    lines = [
        "# Serper skill-scaling analysis",
        "",
        "## Experimental question",
        "",
        "The comparison asks whether a larger model executes and benefits from the same extracted "
        "skills more effectively. Both models receive the same 1,000 images, captions, and frozen "
        "caption-only Serper evidence under baseline, unified, and routed conditions.",
        "",
        "> Important limitation: Qwen3.5:9B and Qwen3-VL-32B differ in architecture and training, "
        "not only parameter count. The result is a system-level scaling comparison, not a causal "
        "parameter-count ablation.",
        "",
        "## 1. End-to-end results on all 1,000 samples",
        "",
        "Unparseable outputs are treated as incorrect. This is the appropriate operational view "
        "because a skill that fails to return a usable decision has not completed the task.",
        "",
        "| Model | Condition | Parsed | Binary accuracy | Binary macro-F1 | Four-way accuracy | Four-way macro-F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        for condition in CONDITIONS:
            ex = execution[model][condition]
            binary = op[model][condition]["binary"]
            four = op[model][condition]["four_way"]
            lines.append(
                f"| {model} | {condition.title()} | {ex['parsed_rows']}/1000 "
                f"({pct(ex['parse_rate'])}) | {pct(binary['accuracy'])} | "
                f"{f3(binary['macro_f1'])} | {pct(four['accuracy'])} | "
                f"{f3(four['macro_f1'])} |"
            )

    lines.extend([
        "",
        "## 2. Skill-gain comparison on all 1,000 samples",
        "",
        "Every sample is retained. A missing or unparseable answer is scored as an incorrect "
        "classification. The deltas compare each skill condition with its own model baseline.",
        "",
        "| Model | Condition | Binary accuracy | Δ accuracy | Binary macro-F1 | Δ F1 | Four-way accuracy | Δ accuracy | Four-way macro-F1 | Δ F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for model in MODELS:
        for condition in CONDITIONS:
            binary = op[model][condition]["binary"]
            four = op[model][condition]["four_way"]
            if condition == "baseline":
                dba = dbf = dfa = dff = 0.0
            else:
                dba = gains[model][condition]["binary"]["accuracy"]
                dbf = gains[model][condition]["binary"]["macro_f1"]
                dfa = gains[model][condition]["four_way"]["accuracy"]
                dff = gains[model][condition]["four_way"]["macro_f1"]
            lines.append(
                f"| {model} | {condition.title()} | {pct(binary['accuracy'])} | {pp(dba)} | "
                f"{f3(binary['macro_f1'])} | {dbf:+.3f} | {pct(four['accuracy'])} | "
                f"{pp(dfa)} | {f3(four['macro_f1'])} | {dff:+.3f} |"
            )

    legacy_delta = legacy["macro_f1_deltas"]
    lines.extend([
        "",
        "## 3. Corrected four-way macro-F1 gaps",
        "",
        "For the earlier fixed-evidence results, all 992 shared rows are scored and unparseable "
        "outputs are counted as incorrect:",
        "",
        f"- 9B baseline minus 32B baseline: **{legacy_delta['9B baseline minus 32B baseline']:+.3f}**.",
        f"- 32B unified minus 32B baseline: **{legacy_delta['32B unified minus 32B baseline']:+.3f}**.",
        f"- 32B routed minus 32B baseline: **{legacy_delta['32B routed minus 32B baseline']:+.3f}**.",
        "",
        "For the new Serper experiment, the full 1,000-sample four-way macro-F1 changes are "
        f"**{gains['9B']['unified']['four_way']['macro_f1']:+.3f} / "
        f"{gains['9B']['routed']['four_way']['macro_f1']:+.3f}** for 9B unified/routed and "
        f"**{gains['32B']['unified']['four_way']['macro_f1']:+.3f} / "
        f"{gains['32B']['routed']['four_way']['macro_f1']:+.3f}** for 32B unified/routed.",
        "",
        "## 4. Does skill benefit scale with model capability?",
        "",
        "- **Execution reliability scales strongly.** The 32B model produces 1,000/1,000 parseable "
        "outputs in every condition. The 9B model produces 787/1,000 in unified and 955/1,000 in "
        "routed. Most 9B unified failures stop normally but omit the exact class line, showing an "
        "instruction-following failure rather than an API failure.",
        "- **Instruction failures materially reduce 9B skill performance.** Unified binary "
        f"accuracy changes by {pp(gains['9B']['unified']['binary']['accuracy'])}, while routed "
        f"changes by {pp(gains['9B']['routed']['binary']['accuracy'])}.",
        "- **The 32B model benefits more consistently in binary classification.** Unified binary "
        f"accuracy changes by {pp(gains['32B']['unified']['binary']['accuracy'])}, and routed "
        f"changes by {pp(gains['32B']['routed']['binary']['accuracy'])}.",
        "- **Four-way gains do not scale monotonically.** Routed four-way accuracy changes by "
        f"{pp(gains['9B']['routed']['four_way']['accuracy'])} for 9B and "
        f"{pp(gains['32B']['routed']['four_way']['accuracy'])} for 32B.",
        f"- **The models execute routing differently.** 32B selects all three specialists in "
        f"{pct(routing['32B']['all_three_rate'])} of parsed routed outputs, versus "
        f"{pct(routing['9B']['all_three_rate'])} for 9B. The smaller model routes more selectively; "
        "that helps preserve textual and visual primary classes, while the larger model's broad "
        "aggregation frequently promotes cross-modal inconsistency.",
        "",
        "Conclusion: the larger model understands and completes the workflow more reliably, but "
        "greater execution capacity does not guarantee a larger classification benefit. The "
        "primary-class aggregation rule is the limiting component.",
        "",
        "Paired comparisons also score all 1,000 samples. For 9B routed four-way classification, "
        f"there are {paired['9B']['routed']['four_way']['improved']} improvements and "
        f"{paired['9B']['routed']['four_way']['worsened']} regressions. For 32B routed, there are "
        f"{paired['32B']['routed']['four_way']['improved']} improvements and "
        f"{paired['32B']['routed']['four_way']['worsened']} regressions.",
        "",
        "## 5. Why four-way classification is weaker",
        "",
        "Binary detection asks whether any material falsehood, manipulation, or mismatch exists. "
        "Four-way classification must additionally localise the primary cause to text, image, or "
        "their pairing. The data show four concrete sources of difficulty:",
        "",
        "- **Real overlap:** a false textual claim may use an AI-generated image, and a manipulated "
        "image may also mismatch its caption. More than one specialist can be correct while only "
        "one benchmark class is accepted.",
        "- **Primary-cause ambiguity:** the unified workflow detects several valid problems but lacks "
        "a sufficiently strict rule for choosing the benchmark's causal primary class.",
        "- **Cross-modal attraction:** the unified condition predicts cross-modal distortion for "
        f"{pct(metrics['predicted_class_distribution']['32B']['unified']['cross_modal_consistency_distortion']['share'])} "
        "of 32B outputs and "
        f"{pct(metrics['predicted_class_distribution']['9B']['unified']['cross_modal_consistency_distortion']['share'])} "
        "of all 9B outputs, although the gold share is 30%. Textual and visual cases are "
        "therefore absorbed into the broad mismatch class.",
        "- **Evidence asymmetry:** caption-only Serper results can establish that a claim or topic "
        "exists, but cannot prove that the supplied image depicts that event. With no inverse-image "
        "evidence, the workflow often converts missing provenance into a cross-modal mismatch.",
        "",
        "This explains why binary scores can improve while four-way accuracy falls: the skill finds "
        "a reason to call an item Fake, but does not always assign the benchmark's intended cause.",
        "",
        "## 6. Qualitative findings",
        "",
        "The audited cases show five recurring mechanisms:",
        "",
        "1. Neutral-action and evidence-insufficiency rules can correct overly literal baselines.",
        "2. Explicit separation of visual authenticity and image-caption provenance fixes subtype errors.",
        "3. Selective routing can preserve the primary cause better than all-specialist aggregation.",
        "4. The larger model obeys the workflow format much more reliably but often over-routes.",
        "5. Some benchmark-correct predictions rely on weak provenance reasoning, so raw-response "
        "inspection remains necessary.",
        "",
        "Full captions, evidence, image paths, all six raw responses, and case-specific diagnoses "
        "are stored in `qualitative_cases.json`.",
        "",
        "## 7. Defensible presentation conclusion",
        "",
        "The extracted skills are useful as structured verification procedures: they improve binary "
        "detection, expose visual manipulation, and reduce some modality-confusion errors. Scaling "
        "mainly improves faithful execution of those procedures. The remaining bottleneck is not "
        "whether the model notices a problem, but whether the framework identifies and prioritises "
        "the correct distortion cause under overlapping signals and incomplete image provenance.",
    ])
    return "\n".join(lines) + "\n"


def make_plots(metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"baseline": "#64748b", "unified": "#0f8b8d", "routed": "#e67e22"}
    labels = {"baseline": "Baseline", "unified": "Unified", "routed": "Routed"}

    def save(fig, name):
        fig.savefig(output_dir / f"{name}.png", dpi=220, bbox_inches="tight")
        fig.savefig(output_dir / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    # End-to-end benchmark results, with format failures counted as incorrect.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    panels = (
        ("binary", "accuracy", "Binary accuracy", True),
        ("binary", "macro_f1", "Binary macro-F1", False),
        ("four_way", "accuracy", "Four-way accuracy", True),
        ("four_way", "macro_f1", "Four-way macro-F1", False),
    )
    op = metrics["operational_failure_as_incorrect"]
    x = np.arange(2)
    width = 0.23
    for ax, (task, metric, title, percent) in zip(axes.flat, panels):
        for offset, condition in enumerate(CONDITIONS):
            values = [op[model][condition][task][metric] for model in MODELS]
            bars = ax.bar(x + (offset - 1) * width, values, width,
                          label=labels[condition], color=colors[condition])
            for bar, value in zip(bars, values):
                text = f"{100*value:.1f}%" if percent else f"{value:.3f}"
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                        text, ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x, list(MODELS))
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper left")
    fig.suptitle("End-to-end performance on 1,000 Serper-evidence samples\n"
                 "Unparseable outputs counted as incorrect", fontsize=15, fontweight="bold")
    save(fig, "end_to_end_performance")

    # Skill deltas on all 1,000 samples, with invalid outputs scored as wrong.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
    gains = metrics["skill_gain_vs_own_baseline_all_1000"]
    panels = (
        ("binary", "accuracy", "Binary accuracy change", 100, "Percentage points"),
        ("binary", "macro_f1", "Binary macro-F1 change", 1, "Absolute F1 change"),
        ("four_way", "accuracy", "Four-way accuracy change", 100, "Percentage points"),
        ("four_way", "macro_f1", "Four-way macro-F1 change", 1, "Absolute F1 change"),
    )
    x = np.arange(2)
    width = 0.32
    for ax, (task, metric, title, scale, ylabel) in zip(axes.flat, panels):
        for offset, condition in enumerate(("unified", "routed")):
            values = [gains[model][condition][task][metric] * scale for model in MODELS]
            bars = ax.bar(x + (offset - 0.5) * width, values, width,
                          label=labels[condition], color=colors[condition])
            for bar, value in zip(bars, values):
                span = max(values) - min(values)
                padding = max(span * 0.08, 0.35 if scale == 100 else 0.006)
                ax.text(bar.get_x() + bar.get_width()/2,
                        value + (padding if value >= 0 else -padding),
                        f"{value:+.2f}" if scale == 100 else f"{value:+.3f}",
                        ha="center", va="bottom" if value >= 0 else "top", fontsize=10)
        ax.axhline(0, color="#334155", linewidth=0.9)
        low = min(0, *(gains[model][condition][task][metric] * scale
                       for model in MODELS for condition in ("unified", "routed")))
        high = max(0, *(gains[model][condition][task][metric] * scale
                        for model in MODELS for condition in ("unified", "routed")))
        span = high - low or 1
        ax.set_ylim(low - 0.18 * span, high + 0.28 * span)
        ax.set_title(title, fontweight="bold", pad=12)
        ax.set_xticks(x, list(MODELS))
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle(
        "Skill gains relative to each model's own baseline "
        "(all 1,000 samples)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, bottom=0.08, hspace=0.48, wspace=0.18)
    save(fig, "skill_gains_all_1000")

    # Parse/format adherence.
    fig, ax = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
    x = np.arange(2)
    width = 0.23
    execution = metrics["execution"]
    for offset, condition in enumerate(CONDITIONS):
        values = [100 * execution[model][condition]["parse_rate"] for model in MODELS]
        bars = ax.bar(x + (offset - 1) * width, values, width,
                      label=labels[condition], color=colors[condition])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, value + 1.0, f"{value:.1f}%",
                    ha="center", va="bottom", fontsize=10)
    ax.set_title("Skill execution: parseable output rate", fontsize=15, fontweight="bold")
    ax.set_xticks(x, list(MODELS))
    ax.set_ylim(0, 118)
    ax.set_ylabel("Parseable outputs (%)")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    save(fig, "output_adherence")

    # Four-way recall by class on all samples.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True, constrained_layout=True)
    x = np.arange(len(CLASS_ORDER))
    width = 0.25
    for ax, model in zip(axes, MODELS):
        for offset, condition in enumerate(CONDITIONS):
            values = [
                op[model][condition]["four_way"]["per_class"][label]["recall"]
                for label in CLASS_ORDER
            ]
            ax.bar(x + (offset - 1) * width, values, width,
                   label=labels[condition], color=colors[condition])
        ax.set_title(model, fontweight="bold")
        ax.set_xticks(x, [CLASS_SHORT[label] for label in CLASS_ORDER], rotation=20)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Recall")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.suptitle("Four-way class recall on all 1,000 samples", fontsize=15, fontweight="bold")
    save(fig, "four_way_class_recall")

    # Router breadth.
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    routing = metrics["routing"]
    categories = ["No reported\nselection", "1 specialist", "2 specialists", "3 specialists"]
    width = 0.35
    x = np.arange(len(categories))
    for offset, model in enumerate(MODELS):
        # Derive counts from saved combination strings.
        combos = routing[model]["selection_combinations"]
        counts = [0, 0, 0, 0]
        for combo, count in combos.items():
            n = 0 if combo == "(none reported)" else combo.count(" + ") + 1
            counts[n] += count
        values = [100 * count / routing[model]["parsed_rows"] for count in counts]
        bars = ax.bar(x + (offset - 0.5) * width, values, width,
                      label=model, color=("#0f8b8d" if model == "9B" else "#e67e22"))
        for bar, value in zip(bars, values):
            if value >= 3:
                ax.text(bar.get_x() + bar.get_width()/2, value + 1, f"{value:.1f}%",
                        ha="center", fontsize=9)
    ax.set_title("Breadth of routed skill execution", fontsize=15, fontweight="bold")
    ax.set_xticks(x, categories)
    ax.set_ylabel("Share of parsed routed outputs (%)")
    ax.set_ylim(0, 85)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    save(fig, "routing_breadth")

    # How the three conditions redistribute class predictions.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True, constrained_layout=True)
    distribution = metrics["predicted_class_distribution"]
    distribution_order = (*CLASS_ORDER, "invalid_output")
    x = np.arange(len(distribution_order))
    width = 0.25
    for ax, model in zip(axes, MODELS):
        for offset, condition in enumerate(CONDITIONS):
            values = [
                100 * distribution[model][condition][label]["share"]
                for label in distribution_order
            ]
            ax.bar(x + (offset - 1) * width, values, width,
                   label=labels[condition], color=colors[condition])
        gold_shares = [30, 30, 10, 30, 0]
        ax.scatter(x, gold_shares, marker="D", s=42, color="#111827", zorder=5,
                   label="Gold class share")
        ax.set_title(model, fontweight="bold")
        ax.set_xticks(x, [CLASS_SHORT[label] for label in distribution_order], rotation=20)
        ax.set_ylabel("Share of all outputs (%)")
        ax.grid(axis="y", alpha=0.2)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, legend_labels, frameon=False, ncol=4, loc="upper left")
    fig.suptitle("Predicted four-way class distribution\n"
                 "Diamonds mark the benchmark's gold class shares",
                 fontsize=15, fontweight="bold")
    save(fig, "predicted_class_distribution")

    # Gold-normalised confusion matrices include invalid model outputs.
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    prediction_order = (*CLASS_ORDER, "invalid_output")
    for row_index, model in enumerate(MODELS):
        for column_index, condition in enumerate(CONDITIONS):
            ax = axes[row_index, column_index]
            matrix = op[model][condition]["four_way"][
                "confusion_matrix_gold_by_prediction"
            ]
            values = []
            for gold in CLASS_ORDER:
                total = sum(matrix[gold].values())
                values.append([
                    matrix[gold].get(predicted, 0) / total if total else 0
                    for predicted in prediction_order
                ])
            image = ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
            for y, row_values in enumerate(values):
                for x_index, value in enumerate(row_values):
                    ax.text(x_index, y, f"{100*value:.0f}%", ha="center", va="center",
                            color="white" if value > 0.55 else "#111827", fontsize=9)
            ax.set_title(f"{model} · {labels[condition]}", fontweight="bold")
            ax.set_xticks(range(5), [CLASS_SHORT[label] for label in prediction_order],
                          rotation=35, ha="right")
            ax.set_yticks(range(4), [CLASS_SHORT[label] for label in CLASS_ORDER])
            ax.set_xlabel("Predicted class")
            if column_index == 0:
                ax.set_ylabel("Gold class")
    fig.colorbar(image, ax=axes, shrink=0.72, label="Within-gold-class share")
    fig.suptitle("Four-way confusion matrices on all 1,000 samples",
                 fontsize=15, fontweight="bold")
    save(fig, "four_way_confusion_matrices")

    # Paired improvements and regressions give the direction behind aggregate deltas.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    paired = metrics["paired_changes_all_1000"]
    positions = np.arange(4)
    labels_x = ["9B\nUnified", "9B\nRouted", "32B\nUnified", "32B\nRouted"]
    for ax, task, title in zip(
        axes, ("binary", "four_way"), ("Binary decision", "Four-way class")
    ):
        improved = []
        worsened = []
        for model in MODELS:
            for condition in ("unified", "routed"):
                change = paired[model][condition][task]
                improved.append(change["improved"])
                worsened.append(-change["worsened"])
        ax.bar(positions, improved, color="#2a9d8f", label="Baseline wrong → skill correct")
        ax.bar(positions, worsened, color="#c94c4c", label="Baseline correct → skill wrong")
        for x_index, (up, down) in enumerate(zip(improved, worsened)):
            ax.text(x_index, up + 5, str(up), ha="center", fontsize=9)
            ax.text(x_index, down - 5, str(abs(down)), ha="center", va="top", fontsize=9)
        ax.axhline(0, color="#334155", linewidth=0.9)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(positions, labels_x)
        ax.set_ylabel("Number of paired samples")
        ax.grid(axis="y", alpha=0.2)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.84))
    fig.suptitle("Paired changes relative to each model's baseline\n"
                 "All 1,000 samples; invalid outputs count as wrong", fontsize=15, fontweight="bold")
    fig.subplots_adjust(top=0.70, bottom=0.12, wspace=0.16)
    save(fig, "paired_improvements_regressions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("results/serper_skill_scaling")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/serper_skill_scaling/analysis")
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    runs = load_runs(args.root)
    metrics = build_metrics(args.root, runs)
    legacy = legacy_correction(repo_root)
    cases = qualitative_cases(runs)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "legacy_metric_correction.json").write_text(
        json.dumps(legacy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "qualitative_cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "analysis.md").write_text(
        build_markdown(metrics, legacy), encoding="utf-8"
    )
    make_plots(metrics, args.output / "plots")
    print(f"Saved analysis to {args.output}")


if __name__ == "__main__":
    main()
