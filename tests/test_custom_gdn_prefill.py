from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from gdnbench import reference
from gdnbench.backbone import SlotBackbone
from gdnbench.model import Qwen35
from gdnbench.slots import Slots, load_submission
from my_submission.custom_gdn_prefill import CustomGDNModel


class CustomGDNPrefillTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.dims = SimpleNamespace(lin_dv=2, eps=1e-5)
        self.reference_model = Qwen35.__new__(Qwen35)
        self.reference_model.dims = self.dims
        self.custom_model = CustomGDNModel.__new__(CustomGDNModel)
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

    @staticmethod
    def _load_backbone_class():
        submission_dir = Path(__file__).resolve().parents[1] / "my_submission"
        return load_submission(str(submission_dir)).backbone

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

    def test_decode_branch_uses_in_place_slots_for_repeated_steps(self):
        reference_cache = self._cache()
        custom_cache = self._cache()
        self.reference_model._gdn(
            0, self.layer, self.prefill_x, reference_cache, self.slots, False
        )
        self.custom_model._gdn(
            0, self.layer, self.prefill_x, custom_cache, self.slots, False
        )

        conv_ptr = custom_cache.conv[0].data_ptr()
        state_ptr = custom_cache.ssm[0].data_ptr()
        for _ in range(3):
            decode_x = torch.randn(2, 1, 4, dtype=torch.bfloat16)
            expected = self.reference_model._gdn(
                0, self.layer, decode_x, reference_cache, self.slots, True
            )
            with patch.object(Qwen35, "_gdn", side_effect=AssertionError("decode delegated to Qwen35")):
                actual = self.custom_model._gdn(
                    0, self.layer, decode_x, custom_cache, self.slots, True
                )

            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(custom_cache.conv[0].data_ptr(), conv_ptr)
            self.assertEqual(custom_cache.ssm[0].data_ptr(), state_ptr)
            self.assertTrue(torch.equal(custom_cache.conv[0], reference_cache.conv[0]))
            self.assertTrue(torch.equal(custom_cache.ssm[0], reference_cache.ssm[0]))

    def test_full_model_prefill_and_repeated_decode_match_qwen35(self):
        hidden, heads, head_dim, intermediate, vocab = 4, 2, 2, 8, 13
        dims = SimpleNamespace(
            hidden=hidden,
            n_layers=2,
            layer_types=("linear_attention", "full_attention"),
            vocab=vocab,
            intermediate=intermediate,
            eps=1e-5,
            n_heads=1,
            n_kv_heads=1,
            head_dim=hidden,
            rotary_dim=2,
            rope_theta=10000.0,
            lin_heads=heads,
            lin_dk=head_dim,
            lin_dv=head_dim,
            conv_k=4,
            conv_dim=3 * heads * head_dim,
            attn_layers=[1],
        )
        weights = {
            "embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
            "norm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "layers.0.input_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "layers.0.post_attention_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "layers.0.mlp.gate_proj.weight": torch.randn(intermediate, hidden, dtype=torch.bfloat16),
            "layers.0.mlp.up_proj.weight": torch.randn(intermediate, hidden, dtype=torch.bfloat16),
            "layers.0.mlp.down_proj.weight": torch.randn(hidden, intermediate, dtype=torch.bfloat16),
            "layers.0.linear_attn.in_proj_qkv.weight": self.layer["qkv"],
            "layers.0.linear_attn.in_proj_z.weight": self.layer["z"],
            "layers.0.linear_attn.in_proj_b.weight": self.layer["b"],
            "layers.0.linear_attn.in_proj_a.weight": self.layer["a"],
            "layers.0.linear_attn.out_proj.weight": self.layer["out"],
            "layers.0.linear_attn.conv1d.weight": self.layer["conv_w"].unsqueeze(1),
            "layers.0.linear_attn.A_log": self.layer["A_log"],
            "layers.0.linear_attn.dt_bias": self.layer["dt_bias"],
            "layers.0.linear_attn.norm.weight": self.layer["norm_w"],
            "layers.1.input_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "layers.1.post_attention_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "layers.1.mlp.gate_proj.weight": torch.randn(intermediate, hidden, dtype=torch.bfloat16),
            "layers.1.mlp.up_proj.weight": torch.randn(intermediate, hidden, dtype=torch.bfloat16),
            "layers.1.mlp.down_proj.weight": torch.randn(hidden, intermediate, dtype=torch.bfloat16),
            "layers.1.self_attn.q_proj.weight": torch.randn(2 * hidden, hidden, dtype=torch.bfloat16),
            "layers.1.self_attn.k_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
            "layers.1.self_attn.v_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
            "layers.1.self_attn.o_proj.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
            "layers.1.self_attn.q_norm.weight": torch.randn(hidden, dtype=torch.bfloat16),
            "layers.1.self_attn.k_norm.weight": torch.randn(hidden, dtype=torch.bfloat16),
        }
        missing = dict(weights)
        del missing["layers.0.linear_attn.in_proj_qkv.weight"]
        with self.assertRaisesRegex(ValueError, "missing"):
            Qwen35(missing, dims)
        unexpected = dict(weights)
        unexpected["layers.0.unexpected.weight"] = torch.empty(1, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            Qwen35(unexpected, dims)
        wrong_shape = dict(weights)
        wrong_shape["layers.0.linear_attn.in_proj_qkv.weight"] = torch.empty(
            1, dtype=torch.bfloat16
        )
        with self.assertRaisesRegex(ValueError, "in_proj_qkv.weight.*shape"):
            Qwen35(wrong_shape, dims)
        mixed_projection_dtype = dict(weights)
        mixed_projection_dtype["layers.0.linear_attn.in_proj_z.weight"] = (
            weights["layers.0.linear_attn.in_proj_z.weight"].float()
        )
        with self.assertRaisesRegex(ValueError, "in_proj_z.weight.*dtype"):
            Qwen35(mixed_projection_dtype, dims)

        reference_model = Qwen35(weights, dims)
        custom_model = CustomGDNModel(weights, dims)
        reference_cache = reference_model.new_cache(batch=2, max_len=6)
        custom_cache = custom_model.new_cache(batch=2, max_len=6)
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])

        expected = reference_model.forward(prompt, reference_cache, self.slots)
        actual = custom_model.forward(prompt, custom_cache, self.slots)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(custom_cache.length, 3)
        self.assertTrue(torch.equal(custom_cache.conv[0], reference_cache.conv[0]))
        self.assertTrue(torch.equal(custom_cache.ssm[0], reference_cache.ssm[0]))

        for token in (torch.tensor([7, 8]), torch.tensor([9, 10]), torch.tensor([11, 12])):
            expected = reference_model.forward(token[:, None], reference_cache, self.slots)
            actual = custom_model.forward(token[:, None], custom_cache, self.slots)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(custom_cache.length, reference_cache.length)
            self.assertTrue(torch.equal(custom_cache.conv[0], reference_cache.conv[0]))
            self.assertTrue(torch.equal(custom_cache.ssm[0], reference_cache.ssm[0]))

        backbone = self._load_backbone_class()(weights, dims)
        self.assertIsInstance(backbone, SlotBackbone)
        self.assertIsInstance(backbone.model, Qwen35)
        self.assertEqual(backbone.model.__class__.__name__, "CustomGDNModel")
        self.assertIsNone(backbone.cache)
        with self.assertRaisesRegex(RuntimeError, "before prefill"):
            backbone.decode(torch.tensor([1, 2]))
        with self.assertRaisesRegex(ValueError, "max_len"):
            backbone.prefill(prompt, max_len=2)
        with self.assertRaisesRegex(TypeError, "torch.int64"):
            backbone.prefill(prompt.float(), max_len=6)

        public_reference = Qwen35(weights, dims)
        public_reference_cache = public_reference.new_cache(batch=2, max_len=6)
        expected = public_reference.forward(prompt, public_reference_cache, self.slots)[:, -1]
        actual = backbone.prefill(prompt, max_len=6)
        self.assertEqual(tuple(actual.shape), (2, vocab))
        self.assertEqual(actual.dtype, weights["embed_tokens.weight"].dtype)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.isfinite(actual.float()).all())
        self.assertEqual(backbone.cache.length, 3)
        self.assertEqual(backbone.cache.max_len, 6)
        self.assertTrue(torch.equal(backbone.cache.conv[0], public_reference_cache.conv[0]))
        self.assertTrue(torch.equal(backbone.cache.ssm[0], public_reference_cache.ssm[0]))
        self.assertTrue(torch.equal(backbone.cache.k[1], public_reference_cache.k[1]))
        self.assertTrue(torch.equal(backbone.cache.v[1], public_reference_cache.v[1]))
        with self.assertRaisesRegex(ValueError, "decode batch"):
            backbone.decode(torch.tensor([7]))
        with self.assertRaisesRegex(ValueError, "exactly one token"):
            backbone.model.forward(
                torch.tensor([[7, 8], [9, 10]]), backbone.cache, self.slots
            )

        for token in (torch.tensor([7, 8]), torch.tensor([9, 10]), torch.tensor([11, 12])):
            expected = public_reference.forward(token[:, None], public_reference_cache, self.slots)[:, -1]
            actual = backbone.decode(token)
            self.assertEqual(tuple(actual.shape), (2, vocab))
            self.assertEqual(actual.dtype, weights["embed_tokens.weight"].dtype)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.isfinite(actual.float()).all())
            self.assertEqual(backbone.cache.length, public_reference_cache.length)
            self.assertTrue(torch.equal(backbone.cache.conv[0], public_reference_cache.conv[0]))
            self.assertTrue(torch.equal(backbone.cache.ssm[0], public_reference_cache.ssm[0]))
            self.assertTrue(torch.equal(backbone.cache.k[1], public_reference_cache.k[1]))
            self.assertTrue(torch.equal(backbone.cache.v[1], public_reference_cache.v[1]))
        with self.assertRaisesRegex(ValueError, "beyond max_len"):
            backbone.decode(torch.tensor([7, 8]))

        old_cache = backbone.cache
        short_prompt = prompt[:1, :2]
        expected = public_reference.forward(
            short_prompt, public_reference.new_cache(batch=1, max_len=4), self.slots
        )[:, -1]
        actual = backbone.prefill(short_prompt, max_len=4)
        self.assertIsNot(backbone.cache, old_cache)
        self.assertEqual(backbone.cache.batch, 1)
        self.assertEqual(backbone.cache.length, 2)
        self.assertEqual(tuple(actual.shape), (1, vocab))
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
