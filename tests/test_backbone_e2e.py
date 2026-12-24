import json
from pathlib import Path
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from scripts.validate_backbone_e2e import (
    cache_layout_errors,
    cache_reset_errors,
    compare_logits,
    expected_batch_count,
    run_backbone_pair,
)
from gdnbench.settings import E2E_LIMITS


DEV_TEST_SET = Path(__file__).resolve().parents[1] / "data" / "dev_test_set.json"


class MockBackbone:
    """CPU-only cache/state mock; it is not a substitute for model/GPU correctness."""

    def __init__(self, flip_logits=False):
        self.cache = None
        self.flip_logits = flip_logits

    def _logits(self, token_ids):
        logits = F.one_hot(token_ids.remainder(3), num_classes=3).float() * 3.0
        return torch.roll(logits, shifts=1, dims=-1) if self.flip_logits else logits

    def prefill(self, token_ids, max_len):
        batch, length = token_ids.shape
        dtype = torch.bfloat16
        conv = torch.zeros(batch, 4, 2, dtype=dtype)
        used = min(length, 2)
        conv[:, :, -used:] = token_ids[:, -used:].to(dtype)[:, None, :]
        ssm = torch.zeros(batch, 1, 2, 2, dtype=torch.float32)
        ssm[:, 0, 0, 0] = token_ids.float().sum(dim=1)
        key = torch.zeros(batch, 1, max_len, 2, dtype=dtype)
        value = torch.zeros_like(key)
        active = token_ids.to(dtype)[:, None, :, None].expand(batch, 1, length, 2)
        key[:, :, :length, :] = active
        value[:, :, :length, :] = active + 0.5
        self.cache = SimpleNamespace(
            batch=batch,
            max_len=max_len,
            length=length,
            conv={0: conv},
            ssm={0: ssm},
            k={1: key},
            v={1: value},
        )
        return self._logits(token_ids[:, -1])

    def decode(self, token_ids):
        position = self.cache.length
        conv = self.cache.conv[0]
        shifted = torch.cat(
            (conv[:, :, 1:], token_ids.to(conv.dtype)[:, None, None].expand(-1, 4, 1)),
            dim=-1,
        )
        conv.copy_(shifted)
        self.cache.ssm[0][:, 0, 0, 0].add_(token_ids.float())
        key = token_ids.to(self.cache.k[1].dtype)[:, None, None].expand(-1, 1, 2)
        self.cache.k[1][:, :, position, :] = key
        self.cache.v[1][:, :, position, :] = key + 0.5
        self.cache.length += 1
        return self._logits(token_ids)


class BackboneE2ETests(unittest.TestCase):
    """These mock tests exercise the runner and cache checks on CPU, not the real checkpoint."""

    @staticmethod
    def _dims():
        return SimpleNamespace(
            gdn_layers=[0],
            attn_layers=[1],
            conv_dim=4,
            conv_k=2,
            lin_heads=1,
            lin_dk=2,
            lin_dv=2,
            n_kv_heads=1,
            head_dim=2,
        )

    def _run(self, batches, custom_flip=False):
        return run_backbone_pair(
            MockBackbone(),
            MockBackbone(flip_logits=custom_flip),
            batches,
            self._dims(),
            vocab=3,
            dtype=torch.bfloat16,
        )

    def test_default_evaluator_set_contains_fourteen_batches(self):
        self.assertEqual(expected_batch_count(), 14)

    def test_development_batches_match_official_input_limits(self):
        with open(DEV_TEST_SET, encoding="utf-8") as stream:
            batches = json.load(stream)["batches"]
        self.assertEqual(len(batches), 14)
        for index, batch in enumerate(batches):
            prompt = batch["prompt"]
            continuation = batch["continuation"]
            self.assertTrue(prompt, f"batch {index} has no prompt rows")
            self.assertEqual(len(prompt), len(continuation), f"batch {index} batch-size mismatch")
            self.assertTrue(all(len(row) == len(prompt[0]) for row in prompt))
            self.assertTrue(all(len(row) == len(continuation[0]) for row in continuation))
            self.assertGreater(len(prompt[0]), 0)
            self.assertLessEqual(len(prompt[0]), E2E_LIMITS["max_prompt"])
            self.assertGreater(len(continuation[0]), 0)
            self.assertLessEqual(len(continuation[0]), E2E_LIMITS["max_decode_steps"])
            self.assertLessEqual(len(prompt), E2E_LIMITS["max_batch"])

    def test_reference_custom_prefill_and_single_decode(self):
        prompt = torch.tensor([[1, 2]])
        continuation = torch.tensor([[0, 1]])
        report = self._run([(prompt, continuation)])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["batches_passed"], 1)
        self.assertEqual(report["batches"][0]["positions_compared"], 2)
        self.assertEqual(report["batches"][0]["metrics"]["top1_agreement"], 1.0)

    def test_repeated_decode_resets_cache_and_handles_batch_variation(self):
        batches = [
            (torch.tensor([[1, 2]]), torch.tensor([[0, 1, 2, 0]])),
            (
                torch.tensor([[1, 2, 0], [2, 1, 0], [0, 2, 1]]),
                torch.tensor([[2, 1, 0], [1, 0, 2], [2, 0, 1]]),
            ),
        ]
        report = self._run(batches)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["cache_validation"]["cache_resets_checked"], 2)
        self.assertEqual(report["cache_validation"]["decode_steps_checked"], 5)
        self.assertEqual(report["batches"][1]["batch_size"], 3)

    def test_mixed_gdn_attention_caches_and_recurrent_updates(self):
        report = self._run([(torch.tensor([[1, 2, 0]]), torch.tensor([[2, 1, 0]]))])
        cache = report["batches"][0]["cache_validation"]
        self.assertTrue(cache["passed"])
        self.assertEqual(cache["state_updates"]["custom"]["conv"]["changed"], 1)
        self.assertEqual(cache["state_updates"]["custom"]["ssm"]["changed"], 1)

    def test_numerical_error_metrics_use_official_e2e_thresholds(self):
        reference = torch.tensor([[4.0, 0.0, 0.0]])
        custom = torch.tensor([[0.0, 4.0, 0.0]])
        result = compare_logits(reference, custom)
        self.assertEqual(result["top1_agreement"], 0.0)
        self.assertGreater(result["mean_kl"], 1e-2)
        self.assertGreater(result["max_abs_error"], 0.0)
        self.assertFalse(result["passed"])

    def test_cache_audit_detects_stale_unused_kv_entries(self):
        model = MockBackbone()
        model.prefill(torch.tensor([[1, 2]]), max_len=4)
        model.cache.k[1][:, :, 3, :] = 1
        errors = cache_layout_errors(
            model.cache, self._dims(), batch=1, max_len=4, expected_length=2,
            dtype=torch.bfloat16,
        )
        self.assertTrue(any("unused tail is not zero" in error for error in errors))

    def test_cache_reset_audit_detects_reused_cache(self):
        cache = SimpleNamespace()
        self.assertTrue(cache_reset_errors(cache, cache))
        self.assertFalse(cache_reset_errors(cache, SimpleNamespace()))


if __name__ == "__main__":
    unittest.main()
