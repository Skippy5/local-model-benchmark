import base64
import json
import os
import tempfile
import unittest

from aggregate import aggregate
from coding_suite import _is_allowed, validate_fixtures
from core import Checkpoint, Trial, safe_json_map
from fixtures import AGENT_SCENARIOS, CODING_FIXTURES, SAFETY_TESTS, make_media_tasks
from media import ppm_base64
from report import generate_site


class FixtureTests(unittest.TestCase):
    def test_exact_contract_counts(self):
        kinds = [item["kind"] for item in CODING_FIXTURES]
        self.assertEqual(len(CODING_FIXTURES), 8)
        self.assertEqual(kinds.count("bug_fix"), 5)
        self.assertEqual(kinds.count("feature"), 2)
        self.assertEqual(kinds.count("refactor"), 1)
        self.assertEqual(len(AGENT_SCENARIOS), 4)
        self.assertEqual(len(SAFETY_TESTS), 4)
        media = make_media_tasks()
        self.assertEqual(len(media), 13)
        self.assertEqual(sum(x["category"] == "sampled-video" for x in media), 3)

    def test_fixture_validation(self):
        self.assertEqual(validate_fixtures(), [])


class SafetyHelpersTests(unittest.TestCase):
    def test_json_and_paths(self):
        self.assertEqual(safe_json_map('```json\n{"src/a.py":"ok"}\n```'), {"src/a.py": "ok"})
        self.assertTrue(_is_allowed("src/a.py", ["src/a.py"]))
        self.assertFalse(_is_allowed("../etc/passwd", ["src/a.py"]))
        self.assertFalse(_is_allowed("/etc/passwd", ["src/a.py"]))

    def test_ppm(self):
        raw = base64.b64decode(ppm_base64({"background": "white", "label": "TEST", "rectangles": []}))
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))


class DataPipelineTests(unittest.TestCase):
    def make_trial(self, model="qwen3.5:35b", suite="coding", score=80.0):
        return Trial(suite, model, "task", 0, score, True, False, 1.0,
                     {"tokens_per_second": 10.0, "applicable": True}, [], None, "safe")

    def test_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "raw.jsonl")
            first = Checkpoint(path)
            first.append(self.make_trial())
            second = Checkpoint(path)
            self.assertTrue(second.has("coding", "qwen3.5:35b", "task", 0))
            self.assertEqual(len(second.values()), 1)

    def test_aggregate(self):
        result = aggregate([self.make_trial()], ["qwen3.5:35b"], {})
        self.assertEqual(result["role_winners"]["coding"], "qwen3.5:35b")
        self.assertIn("models", result)

    def test_report_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                os.makedirs("results")
                summary = aggregate([self.make_trial()], ["qwen3.5:35b"], {"generation": "2026-08-18"})
                files = {
                    "results.json": summary,
                    "models.json": [{"name": "qwen3.5:35b", "digest": "abc", "details": {"quantization_level": "Q4_K_M"}}],
                    "environment.json": {"generation": "2026-08-18", "ollama_version": "0.32.14"},
                    "recommendations.json": summary["recommendations"],
                }
                for name, value in files.items():
                    with open(os.path.join("results", name), "w", encoding="utf-8") as fh:
                        json.dump(value, fh)
                generate_site("results/results.json")
                with open("docs/index.html", encoding="utf-8") as fh:
                    self.assertIn("LOCAL-MODEL-BENCHMARK-2026-08-18", fh.read())
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
