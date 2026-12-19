import json
import os
import tempfile
import unittest
from unittest.mock import patch

from scripts.l4_pipeline import (
    build_pending_benchmark_report,
    build_validation_report,
    inspect_model_directory,
    readiness_blockers,
    raise_for_command_failure,
    write_json_report,
    _case_result,
)


class L4PipelineReportTests(unittest.TestCase):
    @staticmethod
    def _environment(cuda=True, triton=True):
        return {
            "status": "READY" if cuda and triton else "BLOCKED",
            "cuda": {"available": cuda},
            "dependencies": {"triton": {"available": triton}},
            "blockers": [],
            "gpu": {"name": "NVIDIA L4"},
        }

    def test_json_report_creates_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "nested", "reports", "report.json")
            returned = write_json_report(path, {"status": "PENDING", "items": [1, 2]})
            self.assertEqual(returned, os.path.abspath(path))
            with open(path, encoding="utf-8") as stream:
                self.assertEqual(json.load(stream), {"status": "PENDING", "items": [1, 2]})

    def test_validation_report_summarizes_case_results(self):
        report = build_validation_report(
            {
                "gated_rmsnorm": {
                    "cases": [
                        {"passed": True, "case": "shape 1"},
                        {"passed": False, "case": "shape 7", "error": "bad output"},
                    ]
                }
            },
            self._environment(),
        )
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["summary"], {"kernels": 1, "cases": 2, "passed": 1, "failed": 1})

    def test_missing_cuda_is_a_preflight_blocker(self):
        blockers = readiness_blockers(self._environment(cuda=False))
        self.assertTrue(any("CUDA is unavailable" in blocker for blocker in blockers))

    def test_missing_triton_is_a_preflight_blocker(self):
        blockers = readiness_blockers(self._environment(triton=False))
        self.assertTrue(any("Triton is not installed" in blocker for blocker in blockers))

    def test_checkpoint_inspection_requires_every_indexed_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as stream:
                json.dump({}, stream)
            with open(
                os.path.join(directory, "model.safetensors.index.json"),
                "w",
                encoding="utf-8",
            ) as stream:
                json.dump(
                    {"weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"}},
                    stream,
                )
            with open(os.path.join(directory, "part-1.safetensors"), "wb") as stream:
                stream.write(b"test")

            incomplete = inspect_model_directory(directory)
            self.assertFalse(incomplete["available"])
            self.assertEqual(incomplete["missing_shards"], ["part-2.safetensors"])

            with open(os.path.join(directory, "part-2.safetensors"), "wb") as stream:
                stream.write(b"test")
            complete = inspect_model_directory(directory)
            self.assertTrue(complete["available"])
            self.assertEqual(complete["missing_shards"], [])

    def test_pending_benchmark_reports_blockers_without_measurements(self):
        report = build_pending_benchmark_report(
            self._environment(cuda=False, triton=False),
            "No GPU run was performed.",
        )
        self.assertEqual(report["status"], "PENDING")
        self.assertEqual(report["summary"]["shapes"], 0)
        self.assertTrue(report["blockers"])

    def test_case_error_preserves_traceback(self):
        def fail(*_args):
            raise RuntimeError("intentional test failure")

        with patch("scripts.l4_pipeline._evaluate_official_case", side_effect=RuntimeError("intentional test failure")):
            result = _case_result("gated_rmsnorm", fail, (), "unit", "test")
        self.assertFalse(result["passed"])
        self.assertIn("intentional test failure", result["error"])
        self.assertIn("Traceback", result["traceback"])

    def test_modal_nonzero_exit_is_propagated(self):
        raise_for_command_failure("validate", 0)
        with self.assertRaisesRegex(RuntimeError, "validate.*exit code 2"):
            raise_for_command_failure("validate", 2)


if __name__ == "__main__":
    unittest.main()
