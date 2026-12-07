"""Offline tests for query-level Serper caching."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .serper import SerperError, cached_search, load_serper_api_key
from .collect import caption_query, choose_samples, evidence_record, write_manifest


class Response:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps({"organic": [{"title": "example", "link": "https://example.org"}]}).encode()


class SerperCacheTests(unittest.TestCase):
    def test_key_loads_from_ignored_env_file_without_logging_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text('OTHER_KEY=ignore\nSERPER_API_KEY="test-secret"\n')
            with patch.dict("os.environ", {"SERPER_API_KEY": ""}):
                self.assertEqual(load_serper_api_key(path), "test-secret")
            with patch.dict("os.environ", {"SERPER_API_KEY": "environment-secret"}):
                self.assertEqual(load_serper_api_key(path), "environment-secret")

    def test_cache_reuses_response_without_key_or_network(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory)
            with patch("mmmisinfo.retrieval.serper.urlopen", return_value=Response()) as request:
                first, path, hit = cached_search("example claim", "search", cache_dir, "private-test-key")
                second, second_path, second_hit = cached_search("example claim", "search", cache_dir)
            self.assertEqual(request.call_count, 1)
            self.assertFalse(hit)
            self.assertTrue(second_hit)
            self.assertEqual(path, second_path)
            self.assertEqual(first, second)
            self.assertNotIn("private-test-key", path.read_text(encoding="utf-8"))

    def test_cache_miss_requires_key(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(SerperError):
                cached_search("example claim", "search", Path(directory))

    def test_rejects_unknown_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                cached_search("example claim", "unknown", Path(directory), "key")

    def test_pilot_is_balanced_and_queries_use_only_captions(self):
        labels = ("original", "textual_veracity_distortion",
                  "visual_veracity_distortion", "mismatch")
        rows = [{"text": f"caption {i}", "fake_cls": label, "image_path": f"/{i}.png"}
                for i, label in enumerate(labels * 3)]
        first = choose_samples(rows, 2, 42)
        self.assertEqual(first, choose_samples(rows, 2, 42))
        self.assertEqual(len(first), 8)
        self.assertEqual({label: sum(row["fake_cls"] == label for _, row in first)
                          for label in labels}, {label: 2 for label in labels})
        self.assertEqual(caption_query("  claim  with\nspaces "), "claim with spaces")

    def test_pilot_manifest_has_direct_evidence_and_raw_provenance(self):
        annotation = {"text": "claim", "image_path": "/image.png", "fake_cls": "mismatch"}
        result = {"request": {"q": "claim"}, "retrieved_at_utc": "2026-10-11T00:00:00Z",
                  "response": {"organic": [{"title": "Example", "link": "https://example.org",
                                            "snippet": "Relevant text"}]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.jsonl"
            record = evidence_record(7, annotation, result, Path(directory) / "raw.json")
            write_manifest([record], path)
            saved = json.loads(path.read_text().strip())
            self.assertEqual(saved["inverse_evidence"], [])
            self.assertIn("https://example.org", saved["direct_evidence"][0])
            self.assertEqual(saved["raw_response_path"], str(Path(directory) / "raw.json"))


if __name__ == "__main__":
    unittest.main()
