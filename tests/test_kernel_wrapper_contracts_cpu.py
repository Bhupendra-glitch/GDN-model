"""CPU-only wrapper fallback and input-contract tests.

These calls use CPU tensors, so kernel wrappers take their documented reference
fallback and never attempt to launch Triton kernels.
"""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from gdnbench import reference


SUBMISSION_DIR = Path(__file__).resolve().parents[1] / "my_submission"


class CpuKernelWrapperContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(SUBMISSION_DIR) not in sys.path:
            sys.path.insert(0, str(SUBMISSION_DIR))
        if importlib.util.find_spec("triton") is None:
            fake_triton = types.ModuleType("triton")
            fake_triton.jit = lambda fn: fn
            fake_triton.cdiv = lambda n, d: (n + d - 1) // d
            fake_language = types.ModuleType("triton.language")
            fake_language.constexpr = object()
            fake_triton.language = fake_language
            with patch.dict(
                sys.modules,
                {"triton": fake_triton, "triton.language": fake_language},
            ):
                cls._load_wrappers()
        else:
            cls._load_wrappers()

    @classmethod
    def _load_wrappers(cls):
        from kernels import conv1d_decode, conv1d_prefill, gated_rmsnorm, gdn_decode, gdn_prefill

        cls.kernels = {
            "conv1d_prefill": conv1d_prefill.conv1d_prefill,
            "conv1d_decode": conv1d_decode.conv1d_decode,
            "gated_rmsnorm": gated_rmsnorm.gated_rmsnorm,
            "gdn_prefill": gdn_prefill.gdn_prefill,
            "gdn_decode": gdn_decode.gdn_decode,
        }

    def test_noncontiguous_cpu_inputs_match_reference_and_update_state(self):
        dtype = torch.bfloat16

        x = torch.randn(1, 4, 3, dtype=dtype).transpose(1, 2)
        conv_weight = torch.randn(4, 3, dtype=dtype)
        actual_y, actual_conv_state = self.kernels["conv1d_prefill"](x, conv_weight)
        expected_y, expected_conv_state = reference.conv1d_prefill(x, conv_weight)
        self.assertTrue(torch.equal(actual_y, expected_y))
        self.assertTrue(torch.equal(actual_conv_state, expected_conv_state))

        decode_x = torch.randn(3, 1, dtype=dtype).transpose(0, 1)
        decode_state = torch.randn(1, 4, 3, dtype=dtype).transpose(1, 2)
        decode_weight = torch.randn(3, 4, dtype=dtype)
        expected_state = decode_state.clone()
        expected_decode_y = reference.conv1d_decode(decode_x, expected_state, decode_weight)
        actual_decode_y = self.kernels["conv1d_decode"](
            decode_x, decode_state, decode_weight
        )
        self.assertTrue(torch.equal(actual_decode_y, expected_decode_y))
        self.assertTrue(torch.equal(decode_state, expected_state))

        norm_x = torch.randn(5, 2, dtype=dtype).transpose(0, 1)
        norm_z = torch.randn(5, 2, dtype=dtype).transpose(0, 1)
        norm_weight = torch.randn(5, dtype=torch.float32)
        self.assertTrue(torch.equal(
            self.kernels["gated_rmsnorm"](norm_x, norm_z, norm_weight, 1e-6),
            reference.gated_rmsnorm(norm_x, norm_z, norm_weight, 1e-6),
        ))

        heads, dim, batch, seq = 1, 4, 2, 3
        qkv = torch.randn(batch, 3 * heads * dim, seq, dtype=dtype).transpose(1, 2)
        a = torch.randn(batch, seq, heads, dtype=dtype)
        b = torch.randn(batch, seq, heads, dtype=dtype)
        a_log = torch.zeros(heads, dtype=torch.float32)
        dt_bias = torch.zeros_like(a_log)
        actual_o, actual_state = self.kernels["gdn_prefill"](
            qkv, a, b, a_log, dt_bias
        )
        expected_o, expected_state = reference.gdn_prefill(qkv, a, b, a_log, dt_bias)
        self.assertTrue(torch.equal(actual_o, expected_o))
        self.assertTrue(torch.equal(actual_state, expected_state))

        decode_qkv = torch.randn(3 * heads * dim, batch, dtype=dtype).transpose(0, 1)
        decode_a = torch.randn(batch, heads, dtype=dtype)
        decode_b = torch.randn(batch, heads, dtype=dtype)
        state = torch.randn(batch, heads, dim, dim, dtype=torch.float32)
        expected_state = state.clone()
        expected_o = reference.gdn_decode(
            decode_qkv, decode_a, decode_b, a_log, dt_bias, expected_state
        )
        actual_o = self.kernels["gdn_decode"](
            decode_qkv, decode_a, decode_b, a_log, dt_bias, state
        )
        self.assertTrue(torch.equal(actual_o, expected_o))
        self.assertTrue(torch.equal(state, expected_state))

    def test_invalid_shapes_raise_value_error_before_dispatch(self):
        kernels = self.kernels
        with self.assertRaises(ValueError):
            kernels["conv1d_prefill"](torch.empty(1, 2, 3), torch.empty(4, 4))
        with self.assertRaises(ValueError):
            kernels["conv1d_decode"](
                torch.empty(1, 3), torch.empty(1, 4, 4), torch.empty(3, 4)
            )
        with self.assertRaises(ValueError):
            kernels["gated_rmsnorm"](
                torch.empty(2, 3), torch.empty(2, 4), torch.empty(3), 1e-6
            )
        with self.assertRaises(ValueError):
            kernels["gdn_prefill"](
                torch.empty(1, 2, 13),
                torch.empty(1, 2, 1),
                torch.empty(1, 2, 1),
                torch.zeros(1),
                torch.zeros(1),
            )
        with self.assertRaises(ValueError):
            kernels["gdn_decode"](
                torch.empty(1, 12),
                torch.empty(1, 1),
                torch.empty(1, 1),
                torch.zeros(1),
                torch.zeros(1),
                torch.empty(1, 1, 1, 3),
            )
        with self.assertRaises(ValueError):
            kernels["gdn_decode"](
                torch.empty(1, 0),
                torch.empty(1, 1),
                torch.empty(1, 1),
                torch.zeros(1),
                torch.zeros(1),
                torch.empty(1, 1, 0, 0),
            )


if __name__ == "__main__":
    unittest.main()
