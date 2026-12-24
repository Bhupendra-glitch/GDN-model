"""Model location and dimensions (read from the checkpoint's config.json)."""
import json
import math
import os
from dataclasses import dataclass

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def model_path() -> str:
    """Local snapshot of the checkpoint. Set GDN_MODEL_PATH to override; otherwise the HF cache is used (offline)."""
    p = os.environ.get("GDN_MODEL_PATH")
    if p:
        return p
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_ID, local_files_only=True)


@dataclass(frozen=True)
class Dims:
    hidden: int
    n_layers: int
    layer_types: tuple
    vocab: int
    intermediate: int
    eps: float
    n_heads: int          # full-attention query heads
    n_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    lin_heads: int        # Gated DeltaNet heads (key heads == value heads for this model)
    lin_dk: int
    lin_dv: int
    conv_k: int

    @property
    def conv_dim(self) -> int:
        return 2 * self.lin_heads * self.lin_dk + self.lin_heads * self.lin_dv

    @property
    def gdn_layers(self):
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def attn_layers(self):
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]


def load_dims(path: str | None = None) -> Dims:
    config_path = os.path.join(path or model_path(), "config.json")
    with open(config_path, encoding="utf-8") as stream:
        cfg = json.load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Model config must contain a JSON object: {config_path}")
    t = cfg.get("text_config", cfg)
    if not isinstance(t, dict):
        raise ValueError(f"Model text_config must contain a JSON object: {config_path}")
    required = (
        "rope_parameters",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "hidden_size",
        "num_hidden_layers",
        "layer_types",
        "vocab_size",
        "intermediate_size",
        "rms_norm_eps",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    )
    missing = [key for key in required if key not in t]
    if missing:
        raise ValueError(f"Model text_config is missing required fields: {', '.join(missing)}")
    rope = t["rope_parameters"]
    if not isinstance(rope, dict) or "rope_theta" not in rope:
        raise ValueError("Model rope_parameters must contain rope_theta")
    try:
        eps = float(t["rms_norm_eps"])
        rope_theta = float(rope["rope_theta"])
        partial_rotary_factor = float(rope.get("partial_rotary_factor", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("rms_norm_eps and rotary parameters must be numeric") from exc
    if not all(map(math.isfinite, (eps, rope_theta, partial_rotary_factor))):
        raise ValueError("rms_norm_eps and rotary parameters must be finite")
    if t["linear_num_key_heads"] != t["linear_num_value_heads"]:
        raise ValueError("This model implementation requires equal linear key and value head counts")
    integer_fields = (
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    )
    invalid_types = [
        name for name in integer_fields
        if not isinstance(t[name], int) or isinstance(t[name], bool)
    ]
    if invalid_types:
        raise ValueError(f"Model dimensions must be integers: {', '.join(invalid_types)}")
    layer_types = t["layer_types"]
    n_layers = t["num_hidden_layers"]
    if not isinstance(layer_types, list) or len(layer_types) != n_layers:
        raise ValueError(
            f"layer_types must contain exactly num_hidden_layers ({n_layers}) entries"
        )
    if any(not isinstance(layer_type, str) for layer_type in layer_types):
        raise ValueError("layer_types entries must be strings")
    unknown_layers = sorted(set(layer_types) - {"linear_attention", "full_attention"})
    if unknown_layers:
        raise ValueError(f"Unsupported layer_types: {', '.join(unknown_layers)}")
    dims = Dims(
        hidden=t["hidden_size"], n_layers=t["num_hidden_layers"], layer_types=tuple(t["layer_types"]),
        vocab=t["vocab_size"], intermediate=t["intermediate_size"], eps=eps,
        n_heads=t["num_attention_heads"], n_kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
        rotary_dim=int(t["head_dim"] * partial_rotary_factor), rope_theta=rope_theta,
        lin_heads=t["linear_num_value_heads"], lin_dk=t["linear_key_head_dim"], lin_dv=t["linear_value_head_dim"],
        conv_k=t["linear_conv_kernel_dim"],
    )
    positive_dims = {
        "hidden_size": dims.hidden,
        "num_hidden_layers": dims.n_layers,
        "vocab_size": dims.vocab,
        "intermediate_size": dims.intermediate,
        "num_attention_heads": dims.n_heads,
        "num_key_value_heads": dims.n_kv_heads,
        "head_dim": dims.head_dim,
        "linear_num_value_heads": dims.lin_heads,
        "linear_key_head_dim": dims.lin_dk,
        "linear_value_head_dim": dims.lin_dv,
        "linear_conv_kernel_dim": dims.conv_k,
    }
    invalid_dims = [name for name, value in positive_dims.items() if value <= 0]
    if invalid_dims:
        raise ValueError(f"Model dimensions must be positive: {', '.join(invalid_dims)}")
    if dims.lin_dk != dims.lin_dv:
        raise ValueError("This model implementation requires equal linear key and value head dimensions")
    if dims.n_heads % dims.n_kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if dims.rotary_dim <= 0 or dims.rotary_dim > dims.head_dim or dims.rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and no greater than head_dim")
    if (
        not math.isfinite(dims.eps)
        or not math.isfinite(dims.rope_theta)
        or dims.eps <= 0
        or dims.rope_theta <= 0
    ):
        raise ValueError("rms_norm_eps and rope_theta must be finite and positive")
    return dims
