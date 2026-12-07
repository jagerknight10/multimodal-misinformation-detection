import unittest
import tempfile
import json
from pathlib import Path
from PIL import Image

from mmmisinfo.benchmark.m4fc.data import SUBTYPE_QUOTAS_50
from mmmisinfo.benchmark.m4fc.prompts import (
    BASELINE_INSTRUCTIONS, evidence_text, instructions_for, prompt_text,
)
from mmmisinfo.benchmark.m4fc.runner import (
    parse_verdict, run_condition, summarize, _selected_skills,
)


class FakeClient:
    model = "local-fake-model"

    def __init__(self, output="Verdict: true", raises=False):
        self.output = output
        self.raises = raises
        self.calls = 0

    def chat_completions_with_evidence(self, *args, **kwargs):
        self.calls += 1
        if self.raises:
            raise RuntimeError("local simulated failure")
        return {"choices": [{"message": {"content": self.output}}]}

    @staticmethod
    def text_from_chat_response(response):
        return response["choices"][0]["message"]["content"]


class M4FCPilotTests(unittest.TestCase):
    def test_fixed_sample_quotas_are_50_and_balanced(self):
        self.assertEqual(sum(SUBTYPE_QUOTAS_50.values()), 50)
        self.assertEqual(SUBTYPE_QUOTAS_50["true"], 25)
        self.assertEqual(sum(value for key, value in SUBTYPE_QUOTAS_50.items()
                             if key != "true"), 25)

    def test_parse_verdict_requires_explicit_final_label(self):
        self.assertEqual(parse_verdict("Reason.\nVerdict: true"), "true")
        self.assertEqual(parse_verdict("**Verdict: FALSE**"), "false")
        self.assertEqual(parse_verdict("> **Verdict**: false"), "false")
        self.assertEqual(parse_verdict("> **Verdict: true**"), "true")
        self.assertIsNone(parse_verdict("This is likely true."))
        self.assertIsNone(parse_verdict("Verdict: fake"))

    def test_prompts_do_not_add_dataset_labels(self):
        record = {
            "text": "Claim text", "ground_truth_coarse": "false",
            "verdict_subtype": "false (out-of-context)", "evidence": [],
        }
        self.assertNotIn("false (out-of-context)", prompt_text(record))
        self.assertNotIn("ground_truth_coarse", prompt_text(record))
        self.assertIn("No text evidence was available", evidence_text(record))
        self.assertIn("reverse-image-search", BASELINE_INSTRUCTIONS)
        self.assertIn("Verdict: true", instructions_for("routed"))
        self.assertIn("Selected skills:", instructions_for("routed"))

    def test_selected_skill_parser(self):
        self.assertEqual(_selected_skills("Selected skills: visual, cross-modal"),
                         ["visual", "cross-modal"])
        self.assertEqual(_selected_skills("Selected skills: none"), [])

    def test_local_runner_saves_raw_output_and_resumes_missing_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            Image.new("RGB", (4, 4), color="white").save(image)
            records = [
                {"sample_id": "local-true", "index": 0, "text": "claim A",
                 "image_path": str(image), "ground_truth_coarse": "true",
                 "verdict_subtype": "true", "evidence": [],
                 "evidence_hash": "fixed-a"},
                {"sample_id": "local-false", "index": 1, "text": "claim B",
                 "image_path": str(image), "ground_truth_coarse": "false",
                 "verdict_subtype": "false (test)", "evidence": [],
                 "evidence_hash": "fixed-b"},
            ]
            client = FakeClient("Reason.\nVerdict: true")
            run_condition(records, "baseline", client.model, output_root=temp,
                          rpm=0, client=client)
            self.assertEqual(client.calls, 2)
            summary = summarize(temp)
            self.assertEqual(summary["conditions"]["baseline"]["n"], 2)
            self.assertEqual(summary["conditions"]["baseline"]["accuracy"], 0.5)
            saved = [line for line in
                     (Path(temp) / "baseline.jsonl").read_text().splitlines()]
            self.assertIn("Reason.", saved[0])
            run_condition(records, "baseline", client.model, output_root=temp,
                          rpm=0, client=client)
            self.assertEqual(client.calls, 2)

    def test_saved_api_failure_is_terminal(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            Image.new("RGB", (4, 4), color="white").save(image)
            record = {"sample_id": "local-error", "index": 0, "text": "claim",
                      "image_path": str(image), "ground_truth_coarse": "false",
                      "verdict_subtype": "false", "evidence": [],
                      "evidence_hash": "fixed"}
            client = FakeClient(raises=True)
            run_condition([record], "baseline", client.model, output_root=temp,
                          rpm=0, client=client)
            run_condition([record], "baseline", client.model, output_root=temp,
                          rpm=0, client=client)
            self.assertEqual(client.calls, 1)
            retry_client = FakeClient("Reason.\nVerdict: false")
            run_condition([record], "baseline", retry_client.model,
                          output_root=temp, rpm=0, client=retry_client,
                          retry_failed_only=True)
            self.assertEqual(retry_client.calls, 1)
            run_condition([record], "baseline", retry_client.model,
                          output_root=temp, rpm=0, client=retry_client,
                          retry_failed_only=True)
            self.assertEqual(retry_client.calls, 1)
            result = summarize(temp)["conditions"]["baseline"]
            self.assertEqual(result["errors_counted_incorrect"], 0)
            self.assertEqual(result["accuracy"], 1.0)
            attempts = [json.loads(line)["attempt"] for line in
                        (Path(temp) / "baseline.jsonl").read_text().splitlines()]
            self.assertEqual(attempts, [1, 2])


if __name__ == "__main__":
    unittest.main()
