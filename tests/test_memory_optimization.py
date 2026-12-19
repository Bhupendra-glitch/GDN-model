import json
import os
import tempfile
import unittest
from unittest.mock import patch

from scripts.analyze_gpu_memory import (
    build_analysis_report,
    estimate_gdn_prefill_memory,
    static_kernel_memory_notes,
)
from scripts.optimize_gdn_memory import (
    EXPERIMENT_HYPOTHESES,
    build_optimization_report,
    select_fastest_correct_candidate,
)


class GpuMemoryAnalysisTests(unittest.TestCase):
    def test_prefill_memory_accounts_for_partial_chunk_and_dtype(self):
        report = estimate_gdn_prefill_memory(
            batch=2, sequence=65, heads=3, head_dim=4, dtype="bf16"
        )
        self.assertEqual(report["chunks"], 2)
        self.assertEqual(report["padded_sequence"], 128)
        self.assertEqual(report["padding_tokens"], 63)
        self.assertEqual(report["allocation_bytes"]["q_buf"], 6144)
        self.assertEqual(report["allocation_bytes"]["A_buf"], 196608)
        self.assertEqual(report["allocation_bytes"]["Tinv_buf"], 98304)
        self.assertEqual(
            report["baseline_peak_live_tensor_bytes_estimate"],
            sum(report["allocation_bytes"].values()),
        )
        self.assertEqual(
            report["all_live_tensor_bytes_before_return"],
            report["baseline_peak_live_tensor_bytes_estimate"],
        )
        self.assertLess(
            report["optimized_peak_live_tensor_bytes_estimate"],
            report["baseline_peak_live_tensor_bytes_estimate"],
        )

    def test_memory_estimate_respects_exact_chunk_and_fp32_width(self):
        bf16 = estimate_gdn_prefill_memory(1, 64, 2, 8, "bf16")
        fp32 = estimate_gdn_prefill_memory(1, 64, 2, 8, "fp32")
        self.assertEqual(bf16["chunks"], 1)
        self.assertEqual(bf16["padding_tokens"], 0)
        self.assertEqual(fp32["allocation_bytes"]["q_buf"], 2 * bf16["allocation_bytes"]["q_buf"])
        self.assertEqual(fp32["allocation_bytes"]["A_buf"], bf16["allocation_bytes"]["A_buf"])

    def test_invalid_memory_shape_and_dtype_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "sequence"):
            estimate_gdn_prefill_memory(1, 0, 2, 8)
        with self.assertRaisesRegex(ValueError, "dtype"):
            estimate_gdn_prefill_memory(1, 64, 2, 8, "int8")

    def test_static_notes_separate_hypotheses_from_measurements(self):
        notes = static_kernel_memory_notes()
        self.assertEqual(notes["gdn_prefill"]["launches"], 6)
        self.assertIn("BLOCK_V", notes["gdn_decode"]["safe_experiment"])
        lifetime = next(
            item for item in EXPERIMENT_HYPOTHESES
            if item["name"] == "release-consumed-prefill-scratch"
        )
        self.assertEqual(lifetime["status"], "IMPLEMENTED_PENDING_GPU_VALIDATION")
        self.assertIn("benchmark_gdn_memory_lifetime.py", lifetime["benchmark"])

    def test_blocked_reports_are_pending_and_do_not_claim_results(self):
        environment = {
            "status": "BLOCKED",
            "blockers": ["CUDA unavailable", "Triton unavailable"],
        }
        analysis = build_analysis_report(
            environment,
            shape={"batch": 1, "sequence": 65, "heads": 2, "head_dim": 8, "dtype": "bf16"},
        )
        optimization = build_optimization_report(environment)
        self.assertEqual(analysis["gpu_measurements"]["status"], "PENDING")
        self.assertEqual(analysis["gpu_measurements"]["kernel_profiles"], {})
        self.assertEqual(optimization["gpu_execution_status"], "PENDING")
        self.assertEqual(optimization["results"], {})
        self.assertTrue(optimization["production_kernel_changes"])

    def test_only_correctness_passing_candidates_can_be_recommended(self):
        candidates = [
            {"candidate": "incorrect-fast", "correctness_passed": False,
             "timing": {"custom_median_ms": 0.1}},
            {"candidate": "correct-slow", "correctness_passed": True,
             "timing": {"custom_median_ms": 0.5}},
        ]
        self.assertEqual(
            select_fastest_correct_candidate(candidates)["candidate"], "correct-slow"
        )
        self.assertIsNone(select_fastest_correct_candidate([]))

    def test_cli_writes_pending_machine_reports_without_gpu_setup(self):
        from scripts import analyze_gpu_memory, optimize_gdn_memory

        blocked = {"status": "BLOCKED", "blockers": ["CUDA unavailable"]}
        with tempfile.TemporaryDirectory() as directory:
            analysis_path = os.path.join(directory, "nested", "analysis.json")
            optimization_path = os.path.join(directory, "nested", "optimization.json")
            with patch.object(analyze_gpu_memory, "collect_environment", return_value=blocked):
                self.assertEqual(
                    analyze_gpu_memory.main([
                        "--out", analysis_path,
                        "--batch", "1",
                        "--sequence", "65",
                        "--heads", "2",
                        "--head-dim", "8",
                    ]),
                    0,
                )
            with patch.object(optimize_gdn_memory, "collect_environment", return_value=blocked):
                self.assertEqual(
                    optimize_gdn_memory.main(["--out", optimization_path]), 0
                )
            with open(analysis_path, encoding="utf-8") as stream:
                analysis = json.load(stream)
            with open(optimization_path, encoding="utf-8") as stream:
                optimization = json.load(stream)
            self.assertEqual(analysis["static_analysis"]["gdn_prefill_allocation_model"]["chunks"], 2)
            self.assertEqual(optimization["status"], "PENDING")


if __name__ == "__main__":
    unittest.main()
