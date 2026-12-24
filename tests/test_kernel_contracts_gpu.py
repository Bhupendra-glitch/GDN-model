"""Comprehensive GPU kernel contract, dtype, edge-case, and stream tests.

Automatically skipped when CUDA or Triton is unavailable; intended to execute on the
target NVIDIA L4 (or authorized CUDA/Triton host) as part of Phase 3 validation.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import torch

from gdnbench import reference
from gdnbench.kernel_bench import check_case, clone_args, compare, reference_outputs
from gdnbench.settings import BENCH_SHAPES, CHECK_SHAPES, TOLERANCES


HAS_CUDA_TRITON = (
    torch.cuda.is_available()
    and importlib.util.find_spec("triton") is not None
)
SUBMISSION_DIR = Path(__file__).resolve().parents[1] / "my_submission"


def _load_kernels():
    if str(SUBMISSION_DIR) not in sys.path:
        sys.path.insert(0, str(SUBMISSION_DIR))
    from kernels import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill
    return {
        "conv1d_prefill": conv1d_prefill.conv1d_prefill,
        "conv1d_decode": conv1d_decode.conv1d_decode,
        "gdn_prefill": gdn_prefill.gdn_prefill,
        "gdn_decode": gdn_decode.gdn_decode,
        "gated_rmsnorm": gated_rmsnorm.gated_rmsnorm,
    }


@unittest.skipUnless(HAS_CUDA_TRITON, "CUDA and Triton are required for GPU kernel contract tests")
class GpuKernelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernels = _load_kernels()
        cls.device = torch.device("cuda")
        torch.manual_seed(20261224)

    def _assert_matches(self, slot, args, label=""):
        ok, metrics = check_case(self.kernels[slot], slot, args)
        self.assertTrue(ok, f"{slot} failed ({label}): {metrics}")

    def test_conv1d_prefill_dtypes_odd_shapes_and_k(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for B, T, C, K in ((1, 1, 6144, 4), (2, 3, 6144, 4), (3, 37, 192, 4), (2, 65, 192, 4), (2, 17, 128, 3), (2, 17, 128, 5)):
                x = torch.randn(B, T, C, device=self.device, dtype=dtype)
                w = torch.randn(C, K, device=self.device, dtype=dtype)
                self._assert_matches("conv1d_prefill", (x, w), f"{dtype} {(B, T, C, K)}")

        # Unaligned weight pointer fallback (bf16 K=4 shifted by 2 bytes)
        w_base = torch.randn(64 * 4 + 1, device=self.device, dtype=torch.bfloat16)
        w_unaligned = w_base[1:].view(64, 4)
        x = torch.randn(2, 11, 64, device=self.device, dtype=torch.bfloat16)
        self._assert_matches("conv1d_prefill", (x, w_unaligned), "unaligned bf16 weight")

        # Non-contiguous input fallback
        x_nc = torch.randn(11, 2, 64, device=self.device, dtype=torch.bfloat16).transpose(0, 1)
        w = torch.randn(64, 4, device=self.device, dtype=torch.bfloat16)
        self._assert_matches("conv1d_prefill", (x_nc, w), "non-contiguous x")

    def test_conv1d_decode_dtypes_k_mixed_and_inplace_identity(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for B, C, K in ((1, 6144, 4), (3, 6144, 4), (32, 6144, 4), (64, 6144, 4), (7, 129, 3), (5, 64, 1), (4, 64, 5)):
                x = torch.randn(B, C, device=self.device, dtype=dtype)
                state = torch.randn(B, C, K, device=self.device, dtype=dtype)
                w = torch.randn(C, K, device=self.device, dtype=dtype)
                ptr_before = state.data_ptr()
                self._assert_matches("conv1d_decode", (x, state, w), f"{dtype} {(B, C, K)}")
                # Re-verify pointer identity directly
                y = self.kernels["conv1d_decode"](x, state, w)
                self.assertEqual(state.data_ptr(), ptr_before)
                self.assertEqual(y.dtype, dtype)

        # Mixed dtype fallback on generic K=3 path
        x_mix = torch.randn(3, 64, device=self.device, dtype=torch.float16)
        s_mix = torch.randn(3, 64, 3, device=self.device, dtype=torch.bfloat16)
        w_mix = torch.randn(64, 3, device=self.device, dtype=torch.float16)
        self._assert_matches("conv1d_decode", (x_mix, s_mix, w_mix), "mixed dtype K=3")

    def test_gated_rmsnorm_dtypes_odd_dims_and_empty(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for N, D in ((1, 1), (7, 13), (16, 128), (1000, 128), (33, 192), (17, 255), (4096, 128)):
                x = torch.randn(N, D, device=self.device, dtype=dtype)
                z = torch.randn(N, D, device=self.device, dtype=dtype)
                w = torch.randn(D, device=self.device, dtype=torch.float32)
                self._assert_matches("gated_rmsnorm", (x, z, w, 1e-6), f"{dtype} {(N, D)}")

        x0 = torch.empty(0, 128, device=self.device, dtype=torch.bfloat16)
        z0 = torch.empty(0, 128, device=self.device, dtype=torch.bfloat16)
        w0 = torch.ones(128, device=self.device, dtype=torch.float32)
        y0 = self.kernels["gated_rmsnorm"](x0, z0, w0, 1e-6)
        self.assertEqual(tuple(y0.shape), (0, 128))

    def test_gdn_prefill_dtypes_partial_chunks_non_po2_and_zero_inputs(self):
        H = 16
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for B, T, D in ((1, 1, 128), (2, 37, 128), (1, 64, 128), (2, 65, 128), (1, 129, 128), (2, 37, 48)):
                C = 3 * H * D
                qkv = torch.nn.functional.silu(torch.randn(B, T, C, device=self.device, dtype=dtype) * 0.5)
                a = torch.randn(B, T, H, device=self.device, dtype=dtype)
                b = torch.randn(B, T, H, device=self.device, dtype=dtype)
                A_log = torch.randn(H, device=self.device, dtype=torch.float32) * 0.2
                dt_bias = torch.randn(H, device=self.device, dtype=torch.float32) * 0.2
                self._assert_matches("gdn_prefill", (qkv, a, b, A_log, dt_bias), f"{dtype} {(B, T, D)}")

        # All-zero qkv input stability
        z_qkv = torch.zeros(1, 70, 3 * H * 128, device=self.device, dtype=torch.bfloat16)
        z_ab = torch.zeros(1, 70, H, device=self.device, dtype=torch.bfloat16)
        A_log = torch.zeros(H, device=self.device, dtype=torch.float32)
        dt_bias = torch.zeros(H, device=self.device, dtype=torch.float32)
        self._assert_matches("gdn_prefill", (z_qkv, z_ab, z_ab.clone(), A_log, dt_bias), "all-zero")

    def test_gdn_decode_dtypes_non_po2_and_256_step_drift(self):
        H = 16
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for B, D in ((1, 128), (3, 128), (7, 128), (2, 48)):
                C = 3 * H * D
                qkv = torch.nn.functional.silu(torch.randn(B, C, device=self.device, dtype=dtype) * 0.5)
                a = torch.randn(B, H, device=self.device, dtype=dtype)
                b = torch.randn(B, H, device=self.device, dtype=dtype)
                A_log = torch.randn(H, device=self.device, dtype=torch.float32) * 0.2
                dt_bias = torch.randn(H, device=self.device, dtype=torch.float32) * 0.2
                state = torch.randn(B, H, D, D, device=self.device, dtype=torch.float32) * 0.1
                self._assert_matches("gdn_decode", (qkv, a, b, A_log, dt_bias, state), f"{dtype} {(B, D)}")

        # 256-step repeated decode state drift check
        B, D = 2, 128
        C = 3 * H * D
        s_ref = torch.zeros(B, H, D, D, device=self.device, dtype=torch.float32)
        s_opt = torch.zeros_like(s_ref)
        A_log = torch.zeros(H, device=self.device, dtype=torch.float32)
        dt_bias = torch.zeros(H, device=self.device, dtype=torch.float32)
        ptr = s_opt.data_ptr()
        for step in range(256):
            qkv = torch.randn(B, C, device=self.device, dtype=torch.bfloat16)
            a = torch.randn(B, H, device=self.device, dtype=torch.bfloat16)
            b = torch.randn(B, H, device=self.device, dtype=torch.bfloat16)
            o_ref = reference.gdn_decode(qkv, a, b, A_log, dt_bias, s_ref)
            o_opt = self.kernels["gdn_decode"](qkv, a, b, A_log, dt_bias, s_opt)
            self.assertEqual(s_opt.data_ptr(), ptr)
            ok, metrics = compare("gdn_decode", [o_opt, s_opt], [o_ref, s_ref])
            self.assertTrue(ok, f"256-step drift at step {step}: {metrics}")

    def test_gdn_unsupported_fast_path_dtypes_use_reference_fallback(self):
        H, D, B = 1, 4, 2
        C = 3 * H * D
        qkv = torch.randn(B, 2, C, device=self.device, dtype=torch.float64)
        a = torch.randn(B, 2, H, device=self.device, dtype=torch.float64)
        b = torch.randn(B, 2, H, device=self.device, dtype=torch.float64)
        A_log = torch.zeros(H, device=self.device, dtype=torch.float32)
        dt_bias = torch.zeros_like(A_log)
        self._assert_matches(
            "gdn_prefill", (qkv, a, b, A_log, dt_bias), "float64 fallback"
        )

        qkv_decode = torch.randn(B, C, device=self.device, dtype=torch.float64)
        a_decode = torch.randn(B, H, device=self.device, dtype=torch.float64)
        b_decode = torch.randn(B, H, device=self.device, dtype=torch.float64)
        state = torch.randn(B, H, D, D, device=self.device, dtype=torch.float16)
        self._assert_matches(
            "gdn_decode",
            (qkv_decode, a_decode, b_decode, A_log, dt_bias, state),
            "float64 qkv and float16 state fallback",
        )

    def test_non_default_cuda_stream_execution(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.randn(32, 128, device=self.device, dtype=torch.bfloat16)
            z = torch.randn(32, 128, device=self.device, dtype=torch.bfloat16)
            w = torch.randn(128, device=self.device, dtype=torch.float32)
            y = self.kernels["gated_rmsnorm"](x, z, w, 1e-6)
        stream.synchronize()
        ref = reference.gated_rmsnorm(x, z, w, 1e-6)
        ok, metrics = compare("gated_rmsnorm", [y], [ref])
        self.assertTrue(ok, metrics)


if __name__ == "__main__":
    unittest.main()
