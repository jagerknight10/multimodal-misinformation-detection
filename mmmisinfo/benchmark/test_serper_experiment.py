"""Offline checks for the six-run Serper evidence experiment."""

import json
import tempfile
import unittest
from pathlib import Path

from .serper_compare import compare_models
from .serper_experiment import MODELS, completed_smoke, validate_evidence
from .serper_model_pilot import model_slug


class SerperExperimentTests(unittest.TestCase):
    def test_model_slug_is_safe_and_stable(self):
        self.assertEqual(model_slug("gemma4:26b"), "gemma4_26b")

    def test_incomplete_evidence_is_refused_before_model_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.jsonl"
            path.write_text(json.dumps({"validation_index": 0}) + "\n")
            with self.assertRaisesRegex(ValueError, "1,000 evidence rows"):
                validate_evidence(path, Path(directory) / "annotations.json")

    def test_unparsed_smoke_is_counted_but_transport_error_blocks_full_run(self):
        records = [{"sample_id": str(i), "ground_truth_class": cls} for i, cls in enumerate((
            "real", "textual_veracity_distortion", "visual_veracity_distortion",
            "cross_modal_consistency_distortion"))]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for condition in ("baseline", "unified", "routed"):
                rows = [{"sample_id": str(i), "raw_response": "analysis only",
                         "error": "unparsed_prediction"} for i in range(4)]
                (root / f"{condition}.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n")
            completed_smoke(records, root)
            path = root / "routed.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["error"] = "HTTP 503"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            with self.assertRaisesRegex(ValueError, "Smoke API failed"):
                completed_smoke(records, root)

    def test_comparison_uses_same_rows_and_reports_skill_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model, slug in MODELS.items():
                folder = root / slug
                folder.mkdir()
                for condition in ("baseline", "unified", "routed"):
                    rows = []
                    for sample_id, truth in (("a", "Real"), ("b", "Fake")):
                        prediction = truth
                        if condition == "baseline" and sample_id == "b":
                            prediction = "Real"
                        rows.append({
                            "sample_id": sample_id, "model": model,
                            "condition": condition,
                            "evidence_hash": "same", "skill_bundle_hash": "same",
                            "ground_truth_binary": truth,
                            "ground_truth_class": "real" if truth == "Real"
                                                  else "textual_veracity_distortion",
                            "predicted_binary": prediction,
                            "predicted_class": "real" if prediction == "Real"
                                               else "textual_veracity_distortion",
                            "selected_skills": ["Check_textual_factuality"],
                            "error": None,
                        })
                    (folder / f"{condition}.jsonl").write_text(
                        "\n".join(json.dumps(row) for row in rows) + "\n")
            result = compare_models(root, expected=2)
            self.assertEqual(result["same_rows_across_six_runs"]["binary"]
                             ["same_six_way_complete_rows"], 2)
            self.assertEqual(result["coverage"]["qwen3.5:9b"]["routed"]["parsed"], 2)
            self.assertEqual(result["same_rows_across_six_runs"]["binary"]
                             ["skill_gain_vs_own_baseline"]["qwen3-vl:32b"]
                             ["routed"]["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
