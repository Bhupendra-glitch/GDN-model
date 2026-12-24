import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import benchmark_automation as automation


def _synthetic_result(
    result_type="kernel",
    hardware="NVIDIA L4",
    config=None,
    baseline_status="PASSED",
    optimized_status="PASSED",
    baseline_ms=10.0,
    optimized_ms=4.0,
):
    """Synthetic fixtures exercise reporting logic only; they are never benchmark evidence."""
    env = {
        "hardware_name": hardware,
        "compute_capability": "8.9",
        "gpu_memory_bytes": 24 * 1024**3,
        "cuda_version": "12.8",
        "pytorch_version": "2.5.1",
        "triton_version": "3.1.0",
        "python_version": "3.12.0",
    }

    def side(status, latency):
        measured = status == "PASSED"
        return {
            "status": status,
            "correctness_status": "PASSED" if measured else "FAILED",
            "latency_ms": {
                "median": latency if measured else None,
                "min": latency if measured else None,
                "max": latency if measured else None,
                "mean": latency if measured else None,
                "p95": latency if measured else None,
            },
            "repetitions": 10 if measured else None,
            "throughput": {"value": None, "unit": None},
            "memory_bytes": {
                "peak_allocated": None,
                "peak_reserved": None,
                "peak_extra_allocated": None,
                "peak_extra_reserved": None,
            },
            "error": None,
        }

    return {
        "schema_version": automation.SCHEMA_VERSION,
        "result_type": result_type,
        "run_id": "synthetic-test-fixture",
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "status": "PASSED" if optimized_status == "PASSED" else "FAILED",
        "data_origin": "synthetic_test_fixture",
        "git": {"commit_sha": "synthetic", "branch": "test", "worktree_dirty": False},
        "environment": env,
        "configuration": {},
        "cases": [{
            "case_id": "synthetic:case",
            "status": "PASSED" if optimized_status == "PASSED" else "FAILED",
            "configuration": config or {"shape": [1, 64], "quick_mode": False},
            "processed_items": 1000,
            "baseline": side(baseline_status, baseline_ms),
            "optimized": side(optimized_status, optimized_ms),
            "comparison": {"speedup": None, "latency_reduction_percent": None},
        }],
        "blockers": [],
        "error": None,
    }


class BenchmarkAutomationTests(unittest.TestCase):
    def test_official_cases_match_existing_kernel_and_e2e_settings(self):
        from gdnbench.settings import BENCH_SHAPES, E2E_SCENARIOS

        kernels = automation._official_kernel_cases(quick=False)
        e2e = automation._official_e2e_cases(quick=False)

        self.assertEqual({case["kernel"] for case in kernels}, set(BENCH_SHAPES))
        self.assertEqual(
            len(kernels),
            sum(len(shapes) for shapes in BENCH_SHAPES.values()),
        )
        self.assertEqual(
            [case["scenario"] for case in e2e],
            [scenario["name"] for scenario in E2E_SCENARIOS],
        )
        self.assertEqual([case["configuration"]["timing_rounds"] for case in e2e], [11] * 4)

    def test_pending_results_keep_all_measurements_null(self):
        metadata = {
            "git": {"commit_sha": None, "branch": None, "worktree_dirty": None},
            "environment": {
                "hardware_name": "NVIDIA GeForce RTX 3050 A Laptop GPU",
                "compute_capability": "8.9",
                "gpu_memory_bytes": 4094 * 1024**2,
                "cuda_version": None,
                "cuda_toolkit_version": None,
                "pytorch_version": "2.7.0+cpu",
                "triton_version": None,
                "python_version": "3.13.1",
                "target_gpu": "NVIDIA L4 (24 GB)",
                "target_gpu_match": False,
            },
        }
        results = automation.build_pending_results(
            "blocked-test",
            metadata,
            False,
            ["CUDA is unavailable."],
            {"kernel", "e2e", "memory"},
        )

        for result in results.values():
            self.assertEqual(result["status"], "BLOCKED")
            self.assertTrue(automation.validate_result(result) == [])
            for case in result["cases"]:
                self.assertEqual(case["status"], "PENDING")
                for side in ("baseline", "optimized"):
                    self.assertIsNone(case[side]["latency_ms"]["median"])
                    self.assertIsNone(case[side]["memory_bytes"]["peak_allocated"])
        self.assertEqual(results["kernel"]["data_origin"], "not_measured")

    def test_metric_formulas_and_throughput(self):
        metrics = automation.calculate_metrics(10.0, 4.0, processed_items=1000)

        self.assertEqual(metrics["speedup"], 2.5)
        self.assertEqual(metrics["latency_reduction_percent"], 60.0)
        self.assertEqual(metrics["throughput"], 250000.0)

    def test_metric_calculation_preserves_missing_or_invalid_latency(self):
        for baseline, optimized in ((None, 4.0), (10.0, None), (0, 4.0), (10.0, float("inf"))):
            metrics = automation.calculate_metrics(baseline, optimized, 100)
            self.assertIsNone(metrics["speedup"])
            self.assertIsNone(metrics["throughput"])
        with self.assertRaisesRegex(ValueError, "processed_items"):
            automation.calculate_metrics(10.0, 4.0, processed_items=0)

    def test_comparison_uses_matching_correctness_passing_cases(self):
        baseline = _synthetic_result()
        optimized = _synthetic_result()
        comparison = automation.compare_results(baseline, optimized)

        self.assertEqual(comparison["status"], "PASSED")
        metrics = comparison["cases"][0]["comparison"]
        self.assertEqual(metrics["speedup"], 2.5)
        self.assertEqual(metrics["latency_reduction_percent"], 60.0)
        self.assertEqual(metrics["throughput"], 250000.0)
        self.assertEqual(comparison["data_origin"], "measured")

    def test_incorrectness_blocks_comparison_metrics(self):
        baseline = _synthetic_result()
        optimized = _synthetic_result(
            optimized_status="FAILED",
            optimized_ms=None,
        )
        comparison = automation.compare_results(baseline, optimized)

        self.assertEqual(comparison["cases"][0]["status"], "SKIPPED")
        self.assertIsNone(comparison["cases"][0]["comparison"]["speedup"])
        self.assertIn("pass correctness", comparison["cases"][0]["error"])

    def test_kernel_adapter_discards_any_timing_if_correctness_fails(self):
        case = next(
            case for case in automation._official_kernel_cases(quick=False)
            if case["kernel"] == "gdn_prefill" and case["configuration"]["shape_key"] == "1x4096"
        )
        metadata = {
            "git": {"commit_sha": "synthetic", "branch": "test", "worktree_dirty": False},
            "environment": _synthetic_result()["environment"],
        }
        result = automation._make_result(
            "kernel", "synthetic-test", metadata, [case], "BLOCKED", False
        )
        raw = {
            "kernels": {
                "gdn_prefill": {
                    "passed": False,
                    "shapes": [{
                        "shape": "1x4096",
                        "correctness_passed": False,
                        "timing": {
                            "reference_median_ms": 1.0,
                            "custom_median_ms": 0.5,
                            "repetitions": 10,
                        },
                    }],
                }
            }
        }

        automation._map_kernel_results(result, raw)

        mapped = result["cases"][0]
        self.assertEqual(mapped["optimized"]["status"], "FAILED")
        self.assertEqual(mapped["baseline"]["status"], "SKIPPED")
        self.assertIsNone(mapped["baseline"]["latency_ms"]["median"])
        self.assertIsNone(mapped["optimized"]["latency_ms"]["median"])
        self.assertEqual(result["data_origin"], "not_measured")
        self.assertEqual(automation.validate_result(result), [])

    def test_configuration_mismatch_is_not_compared(self):
        baseline = _synthetic_result()
        optimized = _synthetic_result(config={"shape": [1, 128], "quick_mode": False})

        comparison = automation.compare_results(baseline, optimized)

        self.assertEqual(comparison["cases"][0]["status"], "PENDING")
        self.assertIsNone(comparison["cases"][0]["comparison"]["speedup"])
        self.assertIn("configurations do not match", comparison["cases"][0]["error"])

    def test_hardware_mismatch_rejects_comparison(self):
        baseline = _synthetic_result(hardware="NVIDIA L4")
        optimized = _synthetic_result(hardware="NVIDIA GeForce RTX 3050")

        comparison = automation.compare_results(baseline, optimized)

        self.assertEqual(comparison["status"], "FAILED")
        self.assertIn("Incompatible measurement environments", comparison["cases"][0]["error"])
        self.assertIsNone(comparison["cases"][0]["comparison"]["speedup"])

    def test_result_json_round_trips_and_invalid_structure_is_rejected(self):
        result = _synthetic_result()
        decoded = json.loads(json.dumps(result))
        self.assertEqual(automation.validate_result(decoded), [])

        del decoded["cases"][0]["optimized"]
        self.assertTrue(any("optimized must be an object" in error for error in automation.validate_result(decoded)))

    def test_result_file_serializes_and_reloads(self):
        result = _synthetic_result()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "result.json")
            automation._write_result(path, result)
            restored = automation._load_result_file(path)

        self.assertEqual(restored["data_origin"], "synthetic_test_fixture")
        self.assertEqual(restored["cases"][0]["optimized"]["latency_ms"]["median"], 4.0)

    def test_metadata_distinguishes_driver_gpu_from_cuda_runtime(self):
        environment = {
            "gpu": None,
            "cuda": {"devices": []},
            "nvidia_smi": {
                "devices": [{
                    "name": "NVIDIA GeForce RTX 3050 A Laptop GPU",
                    "compute_capability": "8.9",
                    "total_vram_mib": 4094,
                }]
            },
            "pytorch": {"version": "2.7.0+cpu", "cuda_build": None},
            "dependencies": {"triton": {"version": None}},
            "python": {"version": "3.13.1"},
            "cuda_toolkit": {"version": None},
            "target_gpu": "NVIDIA L4 (24 GB)",
            "target_gpu_match": False,
        }
        with patch.object(automation, "_git_value", side_effect=["abc123", "main", ""]):
            metadata = automation.collect_metadata(environment)

        self.assertEqual(metadata["environment"]["hardware_name"], "NVIDIA GeForce RTX 3050 A Laptop GPU")
        self.assertEqual(metadata["environment"]["gpu_memory_bytes"], 4094 * 1024**2)
        self.assertIsNone(metadata["environment"]["cuda_version"])
        self.assertIsNone(metadata["environment"]["triton_version"])
        self.assertFalse(metadata["environment"]["target_gpu_match"])

    def test_markdown_report_labels_pending_cases_and_null_metrics(self):
        summary = {
            "run_id": "pending-test",
            "generated_at_utc": "2026-01-01T00:00:00Z",
            "status": "BLOCKED",
            "data_origin": "not_measured",
            "environment": {"hardware_name": None},
            "git": {"commit_sha": None, "branch": None},
            "categories": {
                "kernel": {
                    "status": "BLOCKED",
                    "passed": 0,
                    "failed": 0,
                    "pending": 15,
                    "skipped": 0,
                }
            },
            "blockers": ["CUDA unavailable"],
        }
        result = {
            "cases": [{
                "case_id": "gdn_prefill:1x4096",
                "status": "BLOCKED",
                "baseline": {"status": "PENDING", "latency_ms": {"median": None}},
                "optimized": {"status": "PENDING", "latency_ms": {"median": None}},
                "comparison": {"speedup": None},
            }]
        }

        markdown = automation.render_markdown(summary, {"kernel": result})

        self.assertIn("PENDING", markdown)
        self.assertIn("baseline=pending ms", markdown)
        self.assertIn("Missing measurements are `null`", markdown)

    def test_blocked_run_archives_all_pending_suites_without_running_gpu_tools(self):
        environment = {
            "status": "BLOCKED",
            "blockers": ["CUDA is unavailable.", "Triton is not installed."],
            "cuda": {"available": False, "devices": []},
            "nvidia_smi": {"devices": []},
            "pytorch": {"version": "2.7.0+cpu", "cuda_build": None},
            "dependencies": {"triton": {"version": None, "available": False}},
            "python": {"version": "3.13.1"},
            "cuda_toolkit": {"version": None},
            "gpu": None,
            "target_gpu": "NVIDIA L4 (24 GB)",
            "target_gpu_match": False,
        }
        metadata = {
            "git": {"commit_sha": "synthetic", "branch": "test", "worktree_dirty": False},
            "environment": {
                "hardware_name": None,
                "compute_capability": None,
                "gpu_memory_bytes": None,
                "cuda_version": None,
                "cuda_toolkit_version": None,
                "pytorch_version": "2.7.0+cpu",
                "triton_version": None,
                "python_version": "3.13.1",
                "target_gpu": "NVIDIA L4 (24 GB)",
                "target_gpu_match": False,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output_root=directory,
                run_id="blocked-run",
                suite="all",
                quick=False,
                submission=os.path.join(automation.ROOT, "my_submission"),
            )
            with (
                patch.object(automation, "collect_environment", return_value=environment),
                patch.object(automation, "collect_metadata", return_value=metadata),
                patch.object(automation, "_run_existing_tool") as run_tool,
            ):
                exit_code = automation._run(args)

            run_tool.assert_not_called()
            run_dir = os.path.join(directory, "blocked-run")
            with open(os.path.join(run_dir, "benchmark_summary.json"), encoding="utf-8") as stream:
                summary = json.load(stream)
            self.assertEqual(exit_code, 0)
            self.assertEqual(summary["status"], "BLOCKED")
            self.assertEqual(summary["categories"]["kernel"]["pending"], 16)
            for category in ("kernel", "e2e", "memory"):
                path = os.path.join(run_dir, f"{category}_benchmark_results.json")
                with open(path, encoding="utf-8") as stream:
                    result = json.load(stream)
                self.assertEqual(result["status"], "BLOCKED")
                self.assertTrue(all(case["status"] == "PENDING" for case in result["cases"]))
                self.assertEqual(automation.validate_result(result), [])
            with open(os.path.join(run_dir, "benchmark_report.md"), encoding="utf-8") as stream:
                self.assertIn("CUDA is unavailable.", stream.read())


if __name__ == "__main__":
    unittest.main()
