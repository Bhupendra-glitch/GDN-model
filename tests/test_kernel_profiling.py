import json
import os
import tempfile
import unittest
from unittest.mock import patch

from scripts.kernel_tuning import (
    SLOT_ORDER,
    _KernelLaunchProxy,
    _grid_conv_prefill,
    _grid_gated_rmsnorm,
    build_pending_report,
    candidate_configurations,
    candidate_correctness_passed,
    default_launch_configuration,
    select_fastest_candidate,
)
from scripts.l4_pipeline import write_json_report
from gdnbench.timing import summarize_latencies
from gdnbench.e2e_bench import _scenario_work_items


class _FakeKernel:
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            return {"grid": grid, "args": args, "kwargs": kwargs}
        return launch


class KernelProfilingTests(unittest.TestCase):
    def test_latency_summary_includes_nearest_rank_p95_and_extrema(self):
        summary = summarize_latencies(list(range(1, 101)))

        self.assertEqual(summary, {
            "mean_ms": 50.5,
            "median_ms": 50.5,
            "p95_ms": 95,
            "min_ms": 1,
            "max_ms": 100,
            "reps": 100,
        })

    def test_latency_summary_rejects_empty_samples(self):
        with self.assertRaisesRegex(ValueError, "At least one latency sample"):
            summarize_latencies([])

    def test_e2e_token_workload_counts_prefill_and_decode_tokens(self):
        self.assertEqual(
            _scenario_work_items({"kind": "prefill", "batch": 8, "prompt": 512}),
            4096,
        )
        self.assertEqual(
            _scenario_work_items({"kind": "decode", "batch": 64, "steps": 16}),
            64,
        )

    def test_candidate_sets_cover_each_slot_and_keep_default(self):
        for slot in SLOT_ORDER:
            shape = (2, 64) if slot in ("conv1d_prefill", "gdn_prefill") else (
                16 if slot == "gated_rmsnorm" else 4
            )
            candidates = candidate_configurations(slot, shape)
            self.assertEqual(candidates[0], {"name": "wrapper-default", "launch_overrides": {}})
            self.assertGreater(len(candidates), 1)
            self.assertEqual(len({item["name"] for item in candidates}), len(candidates))

    def test_rmsnorm_launch_report_uses_hidden_dimension_not_convolution_width(self):
        params = type("Params", (), {"D": 128, "C": 6144})()
        config = default_launch_configuration("gated_rmsnorm", 4096, params)
        self.assertEqual(config["BLOCK_D"], 128)

    def test_grid_is_recomputed_when_candidate_blocks_change(self):
        x = type("Tensor", (), {"shape": (3, 70, 192)})()
        grid = _grid_conv_prefill((2, 3, 3), (x, None, None, None, None, 70, 192), {
            "BLOCK_C": 64,
            "CHUNK_T": 16,
        })
        self.assertEqual(grid, (3, 5, 3))

        gated_grid = _grid_gated_rmsnorm((8,), (None, None, None, None, 100), {"BLOCK_R": 16})
        self.assertEqual(gated_grid, (7,))

    def test_launch_proxy_passes_candidate_options_and_adjusted_grid(self):
        proxy = _KernelLaunchProxy(
            _FakeKernel(),
            {"BLOCK_C": 64, "num_warps": 2},
            lambda grid, _args, options: (grid[0] * 2, options["BLOCK_C"]),
        )
        result = proxy[(3,)]("input", BLOCK_C=128, num_warps=4)
        self.assertEqual(result["grid"], (6, 64))
        self.assertEqual(result["kwargs"], {"BLOCK_C": 64, "num_warps": 2})

    def test_candidate_is_rejected_if_any_official_case_fails(self):
        self.assertTrue(candidate_correctness_passed([{"passed": True}, {"passed": True}]))
        self.assertFalse(candidate_correctness_passed([{"passed": True}, {"passed": False}]))
        self.assertFalse(candidate_correctness_passed([]))

    def test_recommendation_only_considers_correctness_passing_candidates(self):
        candidates = [
            {"candidate": "fast-but-wrong", "correctness_passed": False,
             "timing": {"custom_median_ms": 0.1}},
            {"candidate": "verified", "correctness_passed": True,
             "timing": {"custom_median_ms": 0.5}},
        ]
        self.assertEqual(select_fastest_candidate(candidates)["candidate"], "verified")

    def test_pending_report_is_machine_readable_and_has_no_results(self):
        environment = {
            "status": "BLOCKED",
            "cuda": {"available": False},
            "dependencies": {"triton": {"available": False}},
            "blockers": ["CUDA unavailable", "Triton unavailable"],
        }
        report = build_pending_report(environment, "Correctness-gated profile.")
        self.assertEqual(report["status"], "PENDING")
        self.assertEqual(report["results"], {})
        self.assertIn("Triton unavailable", report["blockers"])

    def test_profile_and_tuner_write_pending_without_gpu_setup(self):
        from scripts import autotune_kernels, profile_triton_kernels

        blocked = {
            "status": "BLOCKED",
            "cuda": {"available": False},
            "dependencies": {"triton": {"available": False}},
            "blockers": ["CUDA unavailable", "Triton unavailable"],
        }
        with tempfile.TemporaryDirectory() as directory:
            for module, name in (
                (profile_triton_kernels, "profile"),
                (autotune_kernels, "autotune"),
            ):
                path = os.path.join(directory, name, "report.json")
                with patch.object(module, "collect_environment", return_value=blocked), patch.object(
                    module, "load_benchmark_context", side_effect=AssertionError("GPU setup must be skipped")
                ):
                    self.assertEqual(module.main(["--out", path]), 0)
                with open(path, encoding="utf-8") as stream:
                    report = json.load(stream)
                self.assertEqual(report["status"], "PENDING")

    def test_report_directory_creation_is_shared_with_existing_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "nested", "kernel_profile.json")
            write_json_report(path, {"status": "PENDING"})
            self.assertTrue(os.path.isfile(path))

    def test_runtime_failure_is_written_with_traceback_and_nonzero_exit(self):
        from scripts import profile_triton_kernels

        ready = {
            "status": "READY",
            "cuda": {"available": True},
            "dependencies": {"triton": {"available": True}},
            "blockers": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "profile.json")
            with patch.object(profile_triton_kernels, "collect_environment", return_value=ready), patch.object(
                profile_triton_kernels, "load_benchmark_context", side_effect=RuntimeError("test setup failure")
            ):
                self.assertEqual(profile_triton_kernels.main(["--out", path]), 1)
            with open(path, encoding="utf-8") as stream:
                report = json.load(stream)
            self.assertEqual(report["status"], "ERROR")
            self.assertIn("test setup failure", report["traceback"])


if __name__ == "__main__":
    unittest.main()
