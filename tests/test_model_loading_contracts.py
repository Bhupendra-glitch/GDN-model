"""CPU-safe model configuration and checkpoint-metadata contract tests."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from gdnbench.config import load_dims, model_path
from gdnbench.model import Qwen35, _expected_weight_shapes
from gdnbench.weights import PREFIX, load_weights


def _minimal_config():
    return {
        "text_config": {
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "vocab_size": 16,
            "intermediate_size": 12,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "linear_key_head_dim": 2,
            "linear_value_head_dim": 2,
            "linear_conv_kernel_dim": 4,
        }
    }


class ModelLoadingContractTests(unittest.TestCase):
    def _load_config(self, config):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with open(os.path.join(directory.name, "config.json"), "w", encoding="utf-8") as stream:
            json.dump(config, stream)
        return load_dims(directory.name)

    def test_load_dims_accepts_supported_mixed_architecture(self):
        dims = self._load_config(_minimal_config())
        self.assertEqual(dims.layer_types, ("linear_attention", "full_attention"))
        self.assertEqual((dims.lin_dk, dims.lin_dv), (2, 2))
        self.assertEqual(dims.rotary_dim, 2)

    def test_load_dims_rejects_config_mismatches(self):
        config = _minimal_config()
        config["text_config"]["layer_types"] = ["linear_attention"]
        with self.assertRaisesRegex(ValueError, "layer_types"):
            self._load_config(config)

        config = _minimal_config()
        config["text_config"]["linear_value_head_dim"] = 3
        with self.assertRaisesRegex(ValueError, "equal linear key and value head dimensions"):
            self._load_config(config)

        config = _minimal_config()
        config["text_config"]["layer_types"][1] = "unknown_attention"
        with self.assertRaisesRegex(ValueError, "Unsupported layer_types"):
            self._load_config(config)

    def test_weight_loader_reports_missing_shards_and_unavailable_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "No safetensors"):
                load_weights(directory, device="cpu")

            if torch.cuda.is_available():
                self.skipTest("CUDA-unavailable load guard is specific to CPU-only hosts")
            Path(directory, "placeholder.safetensors").touch()
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                load_weights(directory, device="cuda")

    def test_cached_checkpoint_metadata_matches_qwen35_weight_mapping(self):
        checkpoint = os.environ.get("GDN_MODEL_PATH")
        if not checkpoint:
            cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B" / "snapshots"
            snapshots = sorted(
                (path for path in cache_root.iterdir() if path.is_dir()),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            ) if cache_root.is_dir() else []
            checkpoint = str(snapshots[0]) if snapshots else None
        if not checkpoint or not os.path.isfile(os.path.join(checkpoint, "config.json")):
            self.skipTest("Qwen3.5 checkpoint is not present in the local cache")

        dims = load_dims(checkpoint)
        expected = _expected_weight_shapes(dims)
        metadata = {}
        dtype_names = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        shard_paths = sorted(
            Path(checkpoint, name) for name in os.listdir(checkpoint) if name.endswith(".safetensors")
        )
        if not shard_paths:
            self.fail("checkpoint config exists but no safetensors shards were found")
        for shard_path in shard_paths:
            with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    if not key.startswith(PREFIX):
                        continue
                    name = key[len(PREFIX):]
                    self.assertNotIn(name, metadata, f"duplicate checkpoint tensor {name}")
                    tensor_slice = shard.get_slice(key)
                    dtype_name = tensor_slice.get_dtype()
                    self.assertIn(dtype_name, dtype_names, f"unsupported dtype for {name}: {dtype_name}")
                    metadata[name] = (
                        tuple(tensor_slice.get_shape()),
                        dtype_names[dtype_name],
                    )

        self.assertEqual(set(metadata), set(expected))
        meta_weights = {
            name: torch.empty(shape, dtype=dtype, device="meta")
            for name, (shape, dtype) in metadata.items()
        }
        model = Qwen35(meta_weights, dims)
        self.assertEqual(len(model.layers), dims.n_layers)
        self.assertEqual(model.device.type, "meta")

        incomplete = dict(meta_weights)
        del incomplete["layers.0.linear_attn.in_proj_qkv.weight"]
        with self.assertRaisesRegex(ValueError, "missing"):
            Qwen35(incomplete, dims)

        unexpected = dict(meta_weights)
        unexpected["layers.0.unexpected.weight"] = torch.empty(1, device="meta")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            Qwen35(unexpected, dims)


if __name__ == "__main__":
    unittest.main()
