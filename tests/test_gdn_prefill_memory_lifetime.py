import ast
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.analyze_gpu_memory import estimate_gdn_prefill_memory
from scripts.benchmark_gdn_memory_lifetime import build_pending_report


ROOT = Path(__file__).resolve().parents[1]
KERNEL_SOURCE = ROOT / "my_submission" / "kernels" / "gdn_prefill.py"
HAS_CUDA_TRITON = (
    torch.cuda.is_available()
    and importlib.util.find_spec("triton") is not None
)


def _function_node(module, name):
    return next(
        node for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )


def _launch_lines(function):
    launches = {}
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
            continue
        callee = node.func.value
        if isinstance(callee, ast.Name):
            launches[callee.id] = node.lineno
    return launches


def _release_lines(function):
    releases = {}
    for node in ast.walk(function):
        if not isinstance(node, ast.Delete):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                releases[target.id] = node.lineno
    return releases


class GdnPrefillScratchLifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module_ast = ast.parse(KERNEL_SOURCE.read_text(encoding="utf-8"))
        cls.impl = _function_node(cls.module_ast, "_gdn_prefill_impl")

    def test_scratch_is_deleted_after_its_last_launch_consumer(self):
        launches = _launch_lines(self.impl)
        releases = _release_lines(self.impl)
        self.assertGreater(releases["A_buf"], launches["_solve_tril_64x64_kernel"])
        self.assertLess(releases["A_buf"], launches["_chunk_uw_kernel"])

        self.assertGreater(releases["Tinv_buf"], launches["_chunk_uw_kernel"])
        self.assertGreater(releases["v_buf"], launches["_chunk_uw_kernel"])
        self.assertGreater(releases["beta_buf"], launches["_chunk_uw_kernel"])
        self.assertLess(releases["Tinv_buf"], launches["_chunk_fwd_h_kernel"])

        self.assertGreater(releases["u_buf"], launches["_chunk_fwd_h_kernel"])
        self.assertGreater(releases["w_buf"], launches["_chunk_fwd_h_kernel"])
        self.assertLess(releases["u_buf"], launches["_chunk_fwd_o_kernel"])

        for name in ("q_buf", "k_buf", "gc_buf", "h_buf", "vn_buf"):
            self.assertGreater(releases[name], launches["_chunk_fwd_o_kernel"])

    def test_returned_output_and_state_are_not_released(self):
        releases = _release_lines(self.impl)
        self.assertNotIn("o", releases)
        self.assertNotIn("state", releases)
        return_node = next(
            node for node in ast.walk(self.impl)
            if isinstance(node, ast.Return)
            and isinstance(node.value, ast.Tuple)
            and [element.id for element in node.value.elts if isinstance(element, ast.Name)]
            == ["o", "state"]
        )
        self.assertGreater(return_node.lineno, max(releases.values()))

    def test_baseline_and_optimized_entry_points_select_distinct_lifetimes(self):
        baseline = _function_node(self.module_ast, "gdn_prefill_baseline")
        optimized = _function_node(self.module_ast, "gdn_prefill")

        def release_flag(function):
            call = next(
                node for node in ast.walk(function)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_gdn_prefill_impl"
            )
            return next(keyword.value.value for keyword in call.keywords if keyword.arg == "release_scratch")

        self.assertFalse(release_flag(baseline))
        self.assertTrue(release_flag(optimized))

    def test_static_live_memory_estimate_tracks_release_schedule(self):
        estimate = estimate_gdn_prefill_memory(
            batch=1, sequence=4096, heads=16, head_dim=128, dtype="bf16"
        )
        self.assertGreater(estimate["estimated_peak_live_tensor_reduction_bytes"], 0)
        self.assertEqual(
            estimate["optimized_peak_live_tensor_bytes_estimate"],
            max(estimate["optimized_live_bytes_by_phase"].values()),
        )

    def test_padded_qk_rows_are_zeroed_before_chunk_wide_reads(self):
        prep = _function_node(self.module_ast, "_gdn_prefill_prep_kernel")
        stores = {}
        zero_masked_outputs = set()

        for node in ast.walk(prep):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "store" and node.args:
                    destination = node.args[0]
                    if (
                        isinstance(destination, ast.BinOp)
                        and isinstance(destination.left, ast.Name)
                    ):
                        stores[destination.left.id] = node
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("q_hat", "k_hat")
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "where"
                and len(node.value.args) == 3
                and isinstance(node.value.args[0], ast.Name)
                and node.value.args[0].id == "mask_2d"
                and ast.literal_eval(node.value.args[2]) == 0.0
            ):
                zero_masked_outputs.add(node.targets[0].id)

        self.assertEqual(zero_masked_outputs, {"q_hat", "k_hat"})
        for output in ("Q_out", "K_out"):
            self.assertIn(output, stores)
            self.assertNotIn("mask", {keyword.arg for keyword in stores[output].keywords})

    def test_blocked_environment_report_is_explicitly_pending(self):
        report = build_pending_report(
            {"status": "BLOCKED", "blockers": ["CUDA unavailable", "Triton unavailable"]}
        )
        self.assertEqual(report["status"], "PENDING")
        self.assertEqual(report["gpu_execution_status"], "PENDING")
        self.assertEqual(report["measurements"], [])
        self.assertTrue(report["blockers"])

    def test_benchmark_cli_writes_pending_report_without_gpu_initialization(self):
        from scripts import benchmark_gdn_memory_lifetime

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "nested", "lifetime.json")
            blocked = {"status": "BLOCKED", "blockers": ["CUDA unavailable"]}
            with patch.object(benchmark_gdn_memory_lifetime, "collect_environment", return_value=blocked):
                result = benchmark_gdn_memory_lifetime.main(["--out", path])
            self.assertEqual(result, 0)
            with open(path, encoding="utf-8") as stream:
                report = json.load(stream)
            self.assertEqual(report["status"], "PENDING")
            self.assertEqual(report["measurements"], [])

    @unittest.skipUnless(HAS_CUDA_TRITON, "CUDA and Triton are required for kernel lifetime integration tests")
    def test_gpu_baseline_optimized_partial_long_and_repeated_calls(self):
        from gdnbench.kernel_bench import check_case
        from kernels.gdn_prefill import gdn_prefill, gdn_prefill_baseline

        device = torch.device("cuda")
        torch.manual_seed(2026)
        heads, head_dim = 2, 128
        for batch, sequence in ((1, 37), (4, 65), (1, 4096)):
            args = (
                torch.randn(batch, sequence, 3 * heads * head_dim, device=device, dtype=torch.bfloat16),
                torch.randn(batch, sequence, heads, device=device, dtype=torch.bfloat16),
                torch.randn(batch, sequence, heads, device=device, dtype=torch.bfloat16),
                torch.randn(heads, device=device, dtype=torch.float32),
                torch.randn(heads, device=device, dtype=torch.float32),
            )
            for fn in (gdn_prefill_baseline, gdn_prefill):
                passed, metrics = check_case(fn, "gdn_prefill", args)
                self.assertTrue(passed, metrics)

            baseline_out = gdn_prefill_baseline(*args)
            optimized_out = gdn_prefill(*args)
            repeated_out = gdn_prefill(*args)
            torch.cuda.synchronize(device)
            for baseline_tensor, optimized_tensor, repeated_tensor in zip(
                baseline_out, optimized_out, repeated_out
            ):
                self.assertEqual(baseline_tensor.shape, optimized_tensor.shape)
                self.assertEqual(baseline_tensor.dtype, optimized_tensor.dtype)
                self.assertEqual(baseline_tensor.device, optimized_tensor.device)
                self.assertTrue(torch.equal(baseline_tensor, optimized_tensor))
                self.assertTrue(torch.equal(optimized_tensor, repeated_tensor))
                self.assertTrue(torch.isfinite(optimized_tensor).all())


if __name__ == "__main__":
    unittest.main()
