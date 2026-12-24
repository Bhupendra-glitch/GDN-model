"""CPU-runnable static safety, contract, and reference-math tests for all five GDN kernels."""
import ast
import unittest
from pathlib import Path

import torch

from gdnbench import reference
from gdnbench.settings import TOLERANCES


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "my_submission"
KERNELS_DIR = SUBMISSION_DIR / "kernels"
KERNEL_FILES = (
    "gdn_prefill.py",
    "gdn_decode.py",
    "gated_rmsnorm.py",
    "conv1d_prefill.py",
    "conv1d_decode.py",
)
REQUIRED_SLOTS = (
    "conv1d_prefill",
    "conv1d_decode",
    "gdn_prefill",
    "gdn_decode",
    "gated_rmsnorm",
)


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


class StaticKernelSafetyTests(unittest.TestCase):
    def test_submission_exposes_all_required_slots_and_backbone(self):
        tree = _parse(SUBMISSION_DIR / "solution.py")
        functions = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        for name in REQUIRED_SLOTS:
            self.assertIn(name, functions)
        self.assertIn("Backbone", classes)

    def test_no_forbidden_global_state_or_host_sync_calls_in_submission(self):
        files = [KERNELS_DIR / f for f in KERNEL_FILES] + [
            SUBMISSION_DIR / "solution.py",
            SUBMISSION_DIR / "custom_gdn_prefill.py",
        ]
        forbidden_attrs = {"synchronize", "item", "set_default_dtype", "set_default_device"}
        forbidden_chains = (
            "torch.backends.cuda.matmul.allow_tf32",
            "torch.backends.cudnn.allow_tf32",
            "os.environ",
        )
        for path in files:
            source = path.read_text(encoding="utf-8")
            tree = _parse(path)
            for chain in forbidden_chains:
                self.assertNotIn(chain, source, f"Forbidden global mutation {chain} in {path}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr,
                        forbidden_attrs,
                        f"Forbidden host sync/global call .{node.func.attr}() in {path}:{node.lineno}",
                    )

    def test_gdn_prefill_disables_tf32_on_every_tl_dot(self):
        tree = _parse(KERNELS_DIR / "gdn_prefill.py")
        dot_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "dot"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "tl"
        ]
        self.assertGreaterEqual(len(dot_calls), 17)
        for call in dot_calls:
            allow_tf32 = {
                kw.arg: kw.value for kw in call.keywords if kw.arg == "allow_tf32"
            }
            self.assertIn("allow_tf32", allow_tf32, f"Missing allow_tf32 at line {call.lineno}")
            self.assertIsInstance(allow_tf32["allow_tf32"], ast.Constant)
            self.assertIs(allow_tf32["allow_tf32"].value, False, f"allow_tf32 must be False at line {call.lineno}")

    def test_all_kernel_wrappers_guard_cuda_and_contiguity(self):
        for filename in KERNEL_FILES:
            source = (KERNELS_DIR / filename).read_text(encoding="utf-8")
            self.assertIn("is_cuda", source, f"{filename} missing is_cuda guard")
            self.assertIn("is_contiguous", source, f"{filename} missing is_contiguous guard")
            self.assertIn("reference.", source, f"{filename} missing reference fallback")

    def test_gdn_prefill_and_decode_guard_power_of_two_head_dim(self):
        for filename in ("gdn_prefill.py", "gdn_decode.py"):
            source = (KERNELS_DIR / filename).read_text(encoding="utf-8")
            self.assertIn("D & (D - 1)", source, f"{filename} missing power-of-two D guard")

    def test_conv1d_decode_generic_kernel_casts_x_to_state_dtype(self):
        source = (KERNELS_DIR / "conv1d_decode.py").read_text(encoding="utf-8")
        self.assertIn("xv.to(S_ptr.dtype.element_ty)", source)


class ReferenceMathCrossCheckTests(unittest.TestCase):
    """Verify gdnbench/reference.py internal consistency on CPU across odd shapes and dtypes."""

    def test_delta_rule_chunked_matches_sequential_on_odd_lengths(self):
        torch.manual_seed(42)
        for B, T, H, D in ((1, 1, 2, 16), (2, 3, 2, 16), (2, 37, 2, 16), (1, 64, 2, 16), (1, 65, 2, 16), (2, 129, 2, 16)):
            q = torch.randn(B, T, H, D, dtype=torch.float32) * 0.2
            k = torch.randn(B, T, H, D, dtype=torch.float32)
            k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
            v = torch.randn(B, T, H, D, dtype=torch.float32)
            g = -torch.rand(B, T, H, dtype=torch.float32) * 0.5
            beta = torch.sigmoid(torch.randn(B, T, H, dtype=torch.float32))
            o_seq, s_seq = reference.delta_rule_sequential(q, k, v, g, beta)
            o_chk, s_chk = reference.delta_rule_chunked(q, k, v, g, beta)
            self.assertLess((o_seq - o_chk).abs().max().item(), 1e-5, f"o mismatch for {(B, T, H, D)}")
            self.assertLess((s_seq - s_chk).abs().max().item(), 1e-5, f"S mismatch for {(B, T, H, D)}")

    def test_conv1d_prefill_then_decode_matches_full_prefill(self):
        torch.manual_seed(11)
        for dtype in (torch.float32, torch.bfloat16):
            B, T1, T2, C, K = 3, 5, 4, 24, 4
            x = torch.randn(B, T1 + T2, C, dtype=dtype)
            w = torch.randn(C, K, dtype=dtype)
            y_full, s_full = reference.conv1d_prefill(x, w)
            y_p, state = reference.conv1d_prefill(x[:, :T1], w)
            ys = [y_p]
            for t in range(T1, T1 + T2):
                ys.append(reference.conv1d_decode(x[:, t], state, w).unsqueeze(1))
            y_cat = torch.cat(ys, dim=1)
            tol_l2, tol_max = TOLERANCES["conv1d_prefill"][0]
            rel_l2 = (y_cat.float() - y_full.float()).norm().item() / y_full.float().norm().item()
            self.assertLessEqual(rel_l2, tol_l2)
            self.assertTrue(torch.equal(state, s_full))
            self.assertEqual(state.dtype, dtype)

    def test_gdn_prefill_then_decode_matches_full_prefill(self):
        torch.manual_seed(19)
        B, T1, T2, H, D = 2, 65, 5, 2, 16
        C = 3 * H * D
        qkv = torch.randn(B, T1 + T2, C, dtype=torch.bfloat16)
        a = torch.randn(B, T1 + T2, H, dtype=torch.bfloat16)
        b = torch.randn(B, T1 + T2, H, dtype=torch.bfloat16)
        A_log = torch.zeros(H, dtype=torch.float32)
        dt_bias = torch.zeros(H, dtype=torch.float32)
        o_full, s_full = reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
        o_p, state = reference.gdn_prefill(qkv[:, :T1], a[:, :T1], b[:, :T1], A_log, dt_bias)
        os_ = [o_p]
        for t in range(T1, T1 + T2):
            os_.append(reference.gdn_decode(qkv[:, t], a[:, t], b[:, t], A_log, dt_bias, state).unsqueeze(1))
        o_cat = torch.cat(os_, dim=1)
        self.assertLess((o_cat.float() - o_full.float()).abs().max().item(), 1e-2)
        self.assertLess((state - s_full).abs().max().item(), 1e-4)
        self.assertEqual(state.dtype, torch.float32)

    def test_gated_rmsnorm_supports_odd_dim_and_multiple_dtypes(self):
        torch.manual_seed(23)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for N, D in ((1, 1), (7, 13), (33, 100), (16, 128)):
                x = torch.randn(N, D, dtype=dtype)
                z = torch.randn(N, D, dtype=dtype)
                w = torch.randn(D, dtype=torch.float32)
                y = reference.gated_rmsnorm(x, z, w, 1e-6)
                self.assertEqual(tuple(y.shape), (N, D))
                self.assertEqual(y.dtype, dtype)
                self.assertTrue(torch.isfinite(y.float()).all())


if __name__ == "__main__":
    unittest.main()
