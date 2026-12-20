import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.l4_pipeline import (
    _cuda_triton_smoke_test,
    _cuda_toolkit_info,
    _nvidia_smi_info,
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
            "target_gpu_match": True,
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

    def test_non_l4_cuda_gpu_is_a_preflight_blocker(self):
        environment = self._environment()
        environment["gpu"] = {"name": "NVIDIA GeForce RTX 3050 A Laptop GPU"}
        environment["target_gpu_match"] = False

        blockers = readiness_blockers(environment)

        self.assertTrue(any("NVIDIA L4 was not detected" in blocker for blocker in blockers))

    def test_cuda_triton_smoke_is_skipped_when_cuda_is_unavailable(self):
        result = _cuda_triton_smoke_test(cuda_available=False, triton_available=True)
        self.assertEqual(result["status"], "SKIPPED")
        self.assertIsNone(result["passed"])
        self.assertIn("CUDA is unavailable", result["error"])

    def test_cuda_triton_smoke_is_blocked_when_triton_is_unavailable(self):
        result = _cuda_triton_smoke_test(cuda_available=True, triton_available=False)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIsNone(result["passed"])
        self.assertIn("Triton is not installed", result["error"])

    @patch("scripts.l4_pipeline.subprocess.run")
    @patch("scripts.l4_pipeline.shutil.which", return_value="nvidia-smi")
    def test_driver_visible_gpu_is_reported_without_cuda_runtime(self, _which, run):
        run.return_value = Mock(
            stdout="0, NVIDIA GeForce RTX 3050 Laptop GPU, 8.9, 4094, 592.82\n"
        )

        result = _nvidia_smi_info()

        self.assertTrue(result["available"])
        self.assertEqual(
            result["devices"],
            [
                {
                    "index": 0,
                    "name": "NVIDIA GeForce RTX 3050 Laptop GPU",
                    "compute_capability": "8.9",
                    "total_vram_mib": 4094,
                    "driver_version": "592.82",
                }
            ],
        )
        self.assertEqual(
            run.call_args.args[0][1],
            "--query-gpu=index,name,compute_cap,memory.total,driver_version",
        )

    @patch("scripts.l4_pipeline.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 10))
    @patch("scripts.l4_pipeline.shutil.which", return_value="nvidia-smi")
    def test_nvidia_smi_failure_is_reported(self, _which, _run):
        result = _nvidia_smi_info()

        self.assertFalse(result["available"])
        self.assertEqual(result["devices"], [])
        self.assertIn("TimeoutExpired", result["error"])

    @patch("scripts.l4_pipeline.subprocess.run")
    @patch("scripts.l4_pipeline.shutil.which", return_value="nvcc")
    def test_cuda_toolkit_version_is_distinctly_reported(self, _which, run):
        run.return_value = Mock(
            stdout="Cuda compilation tools, release 12.8, V12.8.93\n"
        )

        result = _cuda_toolkit_info()

        self.assertEqual(result, {"available": True, "version": "12.8", "error": None})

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
