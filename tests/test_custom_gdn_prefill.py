import unittest
from types import SimpleNamespace

import torch

from gdnbench import reference
from gdnbench.model import Qwen35
from gdnbench.slots import Slots
from my_submission.custom_gdn_prefill import CustomGDNPrefillModel


class CustomGDNPrefillTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.dims = SimpleNamespace(lin_dv=2, eps=1e-5)
        self.reference_model = Qwen35.__new__(Qwen35)
        self.reference_model.dims = self.dims
        self.custom_model = CustomGDNPrefillModel.__new__(CustomGDNPrefillModel)
        self.custom_model.dims = self.dims

        hidden, heads, head_dim = 4, 2, 2
        self.layer = {
            "qkv": torch.randn(3 * heads * head_dim, hidden, dtype=torch.bfloat16),
            "z": torch.randn(heads * head_dim, hidden, dtype=torch.bfloat16),
            "b": torch.randn(heads, hidden, dtype=torch.bfloat16),
            "a": torch.randn(heads, hidden, dtype=torch.bfloat16),
            "conv_w": torch.randn(3 * heads * head_dim, 4, dtype=torch.bfloat16),
            "A_log": torch.zeros(heads, dtype=torch.float32),
            "dt_bias": torch.zeros(heads, dtype=torch.float32),
            "norm_w": torch.ones(head_dim, dtype=torch.float32),
            "out": torch.randn(hidden, heads * head_dim, dtype=torch.bfloat16),
        }
        self.slots = Slots(
            conv1d_prefill=reference.conv1d_prefill,
            conv1d_decode=reference.conv1d_decode,
            gdn_prefill=reference.gdn_prefill,
            gdn_decode=reference.gdn_decode,
            gated_rmsnorm=reference.gated_rmsnorm,
        )
        self.prefill_x = torch.randn(2, 3, hidden, dtype=torch.bfloat16)

    @staticmethod
    def _cache():
        return SimpleNamespace(conv={}, ssm={})

    def test_prefill_branch_matches_qwen35_and_populates_state(self):
        reference_cache = self._cache()
        custom_cache = self._cache()

        expected = self.reference_model._gdn(
            0, self.layer, self.prefill_x, reference_cache, self.slots, False
        )
        actual = self.custom_model._gdn(
            0, self.layer, self.prefill_x, custom_cache, self.slots, False
        )

        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(custom_cache.conv[0], reference_cache.conv[0]))
        self.assertTrue(torch.equal(custom_cache.ssm[0], reference_cache.ssm[0]))
        self.assertEqual(custom_cache.ssm[0].dtype, torch.float32)

    def test_decode_branch_delegates_to_qwen35(self):
        reference_cache = self._cache()
        custom_cache = self._cache()
        self.reference_model._gdn(
            0, self.layer, self.prefill_x, reference_cache, self.slots, False
        )
        self.custom_model._gdn(
            0, self.layer, self.prefill_x, custom_cache, self.slots, False
        )

        decode_x = torch.randn(2, 1, 4, dtype=torch.bfloat16)
        expected = self.reference_model._gdn(
            0, self.layer, decode_x, reference_cache, self.slots, True
        )
        actual = self.custom_model._gdn(
            0, self.layer, decode_x, custom_cache, self.slots, True
        )

        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(custom_cache.conv[0], reference_cache.conv[0]))
        self.assertTrue(torch.equal(custom_cache.ssm[0], reference_cache.ssm[0]))


if __name__ == "__main__":
    unittest.main()
