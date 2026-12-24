"""The organizers' Qwen3.5-0.8B text model (inference only), with five pluggable kernel slots.

It reproduces transformers' Qwen3.5 text model (checked to 4e-5 in fp32). With the reference kernels in the slots
it is the BASE MODEL that submissions are compared against, and the baseline backbone they are timed against.
The parts outside the slots are plain PyTorch: projections, MLPs, full-attention layers (SDPA), norms, RoPE, LM head.

Gated DeltaNet layer (one of 18):
    qkv = in_proj_qkv(x); z = in_proj_z(x); b = in_proj_b(x); a = in_proj_a(x)
    prefill: qkv, conv_state = conv1d_prefill(qkv, conv_w);  o, ssm_state = gdn_prefill(qkv, a, b, A_log, dt_bias)
    decode:  qkv = conv1d_decode(qkv, conv_state, conv_w);   o = gdn_decode(qkv, a, b, A_log, dt_bias, ssm_state)
    y = gated_rmsnorm(o, z, norm_w, eps);  out = out_proj(y)
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .config import Dims, load_dims, model_path
from .weights import load_weights


def _expected_weight_shapes(dims: Dims) -> dict[str, tuple[int, ...]]:
    shapes = {
        "embed_tokens.weight": (dims.vocab, dims.hidden),
        "norm.weight": (dims.hidden,),
    }
    for i, layer_type in enumerate(dims.layer_types):
        prefix = f"layers.{i}."
        shapes.update({
            prefix + "input_layernorm.weight": (dims.hidden,),
            prefix + "post_attention_layernorm.weight": (dims.hidden,),
            prefix + "mlp.gate_proj.weight": (dims.intermediate, dims.hidden),
            prefix + "mlp.up_proj.weight": (dims.intermediate, dims.hidden),
            prefix + "mlp.down_proj.weight": (dims.hidden, dims.intermediate),
        })
        if layer_type == "linear_attention":
            linear = prefix + "linear_attn."
            channels = dims.conv_dim
            shapes.update({
                linear + "in_proj_qkv.weight": (channels, dims.hidden),
                linear + "in_proj_z.weight": (dims.lin_heads * dims.lin_dv, dims.hidden),
                linear + "in_proj_b.weight": (dims.lin_heads, dims.hidden),
                linear + "in_proj_a.weight": (dims.lin_heads, dims.hidden),
                linear + "out_proj.weight": (dims.hidden, dims.lin_heads * dims.lin_dv),
                linear + "conv1d.weight": (channels, 1, dims.conv_k),
                linear + "A_log": (dims.lin_heads,),
                linear + "dt_bias": (dims.lin_heads,),
                linear + "norm.weight": (dims.lin_dv,),
            })
        else:
            attention = prefix + "self_attn."
            shapes.update({
                attention + "q_proj.weight": (2 * dims.n_heads * dims.head_dim, dims.hidden),
                attention + "k_proj.weight": (dims.n_kv_heads * dims.head_dim, dims.hidden),
                attention + "v_proj.weight": (dims.n_kv_heads * dims.head_dim, dims.hidden),
                attention + "o_proj.weight": (dims.hidden, dims.n_heads * dims.head_dim),
                attention + "q_norm.weight": (dims.head_dim,),
                attention + "k_norm.weight": (dims.head_dim,),
            })
    return shapes


def _validate_model_weights(weights: dict, dims: Dims) -> None:
    if not isinstance(weights, dict):
        raise TypeError("weights must be a dictionary of named tensors")
    if dims.n_layers != len(dims.layer_types):
        raise ValueError(
            f"layer_types has {len(dims.layer_types)} entries, expected {dims.n_layers}"
        )
    if any(not isinstance(layer_type, str) for layer_type in dims.layer_types):
        raise ValueError("layer_types entries must be strings")
    unsupported = sorted(set(dims.layer_types) - {"linear_attention", "full_attention"})
    if unsupported:
        raise ValueError(f"Unsupported layer types: {', '.join(unsupported)}")
    positive_dims = {
        "hidden": dims.hidden,
        "n_layers": dims.n_layers,
        "vocab": dims.vocab,
        "intermediate": dims.intermediate,
        "n_heads": dims.n_heads,
        "n_kv_heads": dims.n_kv_heads,
        "head_dim": dims.head_dim,
        "lin_heads": dims.lin_heads,
        "lin_dk": dims.lin_dk,
        "lin_dv": dims.lin_dv,
        "conv_k": dims.conv_k,
    }
    invalid_dims = [name for name, value in positive_dims.items() if value <= 0]
    if invalid_dims:
        raise ValueError(f"Model dimensions must be positive: {', '.join(invalid_dims)}")
    if dims.n_heads % dims.n_kv_heads:
        raise ValueError("n_heads must be divisible by n_kv_heads")
    if dims.lin_dk != dims.lin_dv:
        raise ValueError("Qwen35 GDN slots require equal linear key and value head dimensions")
    if dims.rotary_dim <= 0 or dims.rotary_dim > dims.head_dim or dims.rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and no greater than head_dim")
    if (
        not math.isfinite(dims.eps)
        or not math.isfinite(dims.rope_theta)
        or dims.eps <= 0
        or dims.rope_theta <= 0
    ):
        raise ValueError("eps and rope_theta must be finite and positive")

    expected = _expected_weight_shapes(dims)
    actual = set(weights)
    missing = sorted(expected.keys() - actual)
    unexpected = sorted(actual - expected.keys())
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected: {', '.join(unexpected)}")
        raise ValueError("Model weight mapping mismatch (" + "; ".join(details) + ")")

    embedding = weights["embed_tokens.weight"]
    if not isinstance(embedding, torch.Tensor):
        raise TypeError("Model weight 'embed_tokens.weight' must be a tensor")
    projection_weights = {"embed_tokens.weight"}
    for i, layer_type in enumerate(dims.layer_types):
        prefix = f"layers.{i}."
        projection_weights.update({
            prefix + "mlp.gate_proj.weight",
            prefix + "mlp.up_proj.weight",
            prefix + "mlp.down_proj.weight",
        })
        attention = prefix + ("linear_attn." if layer_type == "linear_attention" else "self_attn.")
        names = (
            ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight",
             "in_proj_a.weight", "out_proj.weight")
            if layer_type == "linear_attention"
            else ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")
        )
        projection_weights.update(attention + name for name in names)

    for name, expected_shape in expected.items():
        tensor = weights[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Model weight {name!r} must be a tensor")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Model weight {name!r} has shape {tuple(tensor.shape)}, expected {expected_shape}"
            )
        if tensor.device != embedding.device:
            raise ValueError(
                f"Model weight {name!r} is on {tensor.device}, expected {embedding.device}"
            )
        if not tensor.is_floating_point():
            raise ValueError(f"Model weight {name!r} must use a floating-point dtype")
        if name in projection_weights and tensor.dtype != embedding.dtype:
            raise ValueError(
                f"Projection weight {name!r} has dtype {tensor.dtype}, expected {embedding.dtype}"
            )


def rmsnorm_zc(x, w, eps):
    """Qwen3.5 zero-centred RMSNorm: x / rms(x) * (1 + w), computed in fp32."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + w.float())).type_as(x)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


@dataclass
class Cache:
    batch: int
    max_len: int
    length: int = 0
    conv: dict = field(default_factory=dict)    # layer -> [B, C, K]      (input dtype)
    ssm: dict = field(default_factory=dict)     # layer -> [B, H, Dk, Dv] fp32
    k: dict = field(default_factory=dict)       # layer -> [B, kvH, max_len, head_dim]
    v: dict = field(default_factory=dict)


class Qwen35:
    def __init__(self, weights: dict, dims: Dims):
        """weights: {name: tensor} as returned by gdnbench.weights.load_weights (the tensors are used, not copied)."""
        W, d = weights, dims
        _validate_model_weights(W, d)
        self.dims = dims
        self.device, self.dtype = W["embed_tokens.weight"].device, W["embed_tokens.weight"].dtype
        self.embed = W["embed_tokens.weight"]
        self.final_norm = W["norm.weight"]
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = {"type": t, "in_norm": W[p + "input_layernorm.weight"], "post_norm": W[p + "post_attention_layernorm.weight"],
                 "gate": W[p + "mlp.gate_proj.weight"], "up": W[p + "mlp.up_proj.weight"], "down": W[p + "mlp.down_proj.weight"]}
            if t == "linear_attention":
                q = p + "linear_attn."
                L.update(qkv=W[q + "in_proj_qkv.weight"], z=W[q + "in_proj_z.weight"], b=W[q + "in_proj_b.weight"],
                         a=W[q + "in_proj_a.weight"], out=W[q + "out_proj.weight"],
                         conv_w=W[q + "conv1d.weight"].squeeze(1).contiguous(),          # [C, K]
                         A_log=W[q + "A_log"].float().contiguous(),                      # values as rounded to `dtype`
                         dt_bias=W[q + "dt_bias"].float().contiguous(),
                         norm_w=W[q + "norm.weight"].float().contiguous())
            else:
                q = p + "self_attn."
                L.update(q=W[q + "q_proj.weight"], k=W[q + "k_proj.weight"], v=W[q + "v_proj.weight"],
                         o=W[q + "o_proj.weight"], q_norm=W[q + "q_norm.weight"], k_norm=W[q + "k_norm.weight"])
            self.layers.append(L)
        self.inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.device) / d.rotary_dim))

    @classmethod
    def from_pretrained(cls, path: str | None = None, device="cuda", dtype=torch.bfloat16):
        path = path or model_path()
        dims = load_dims(path)
        return cls(load_weights(path, device, dtype), dims)

    # ------------------------------------------------------------------ cache
    def new_cache(self, batch: int, max_len: int) -> Cache:
        if not isinstance(batch, int) or isinstance(batch, bool):
            raise TypeError(f"batch must be an integer, got {type(batch).__name__}")
        if not isinstance(max_len, int) or isinstance(max_len, bool):
            raise TypeError(f"max_len must be an integer, got {type(max_len).__name__}")
        if batch <= 0:
            raise ValueError(f"batch must be positive, got {batch}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        d = self.dims
        c = Cache(batch=batch, max_len=max_len)
        for i in d.attn_layers:
            c.k[i] = torch.zeros(batch, d.n_kv_heads, max_len, d.head_dim, device=self.device, dtype=self.dtype)
            c.v[i] = torch.zeros_like(c.k[i])
        return c

    def _validate_forward_inputs(self, ids: torch.Tensor, cache: Cache):
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
            shape = getattr(ids, "shape", type(ids))
            raise ValueError(f"input_ids must have shape [B, T], got {shape}")
        if ids.dtype != torch.int64:
            raise TypeError(f"input_ids must use torch.int64, got {ids.dtype}")
        if ids.device != self.device:
            raise ValueError(f"input_ids are on {ids.device}, but model weights are on {self.device}")
        B, T = ids.shape
        if B <= 0 or T <= 0:
            raise ValueError(f"input_ids batch and sequence dimensions must be positive, got {(B, T)}")
        if cache is None:
            raise ValueError("cache is required; create one with new_cache()")
        if not isinstance(cache, Cache):
            raise TypeError(f"cache must be a gdnbench.model.Cache, got {type(cache).__name__}")
        if cache.batch != B:
            raise ValueError(f"cache batch is {cache.batch}, but input batch is {B}")
        if cache.max_len <= 0 or cache.length < 0 or cache.length > cache.max_len:
            raise ValueError(
                f"invalid cache bounds: length={cache.length}, max_len={cache.max_len}"
            )
        decode = cache.length > 0
        if decode and T != 1:
            raise ValueError("decode calls must contain exactly one token per sequence")
        if cache.length + T > cache.max_len:
            raise ValueError(
                f"input extends cache to {cache.length + T}, beyond max_len={cache.max_len}"
            )
        return B, T, cache.length, decode

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, ids: torch.Tensor, cache: Cache, slots, all_logits: bool = False) -> torch.Tensor:
        """ids [B, T]. First call on a cache = prefill (any T); later calls = decode (T must be 1).
        Returns logits [B, T, vocab] if all_logits else [B, 1, vocab] (last position)."""
        d = self.dims
        B, T, pos0, decode = self._validate_forward_inputs(ids, cache)
        h = F.embedding(ids, self.embed)
        pos = torch.arange(pos0, pos0 + T, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        for i, L in enumerate(self.layers):
            r = h
            x = rmsnorm_zc(h, L["in_norm"], d.eps)
            x = self._gdn(i, L, x, cache, slots, decode) if L["type"] == "linear_attention" else \
                self._attn(i, L, x, cache, cos, sin, pos0, decode)
            h = r + x
            r = h
            x = rmsnorm_zc(h, L["post_norm"], d.eps)
            x = F.linear(F.silu(F.linear(x, L["gate"])) * F.linear(x, L["up"]), L["down"])
            h = r + x
        h = rmsnorm_zc(h, self.final_norm, d.eps)
        if not all_logits:
            h = h[:, -1:]
        cache.length += T
        return F.linear(h, self.embed)

    def _gdn(self, i, L, x, cache, slots, decode):
        d = self.dims
        B, T, _ = x.shape
        qkv = F.linear(x, L["qkv"])                          # [B, T, C]
        z = F.linear(x, L["z"])                              # [B, T, H*Dv]
        b = F.linear(x, L["b"])                              # [B, T, H]
        a = F.linear(x, L["a"])
        # every tensor handed to a slot is contiguous (no-op copies when it already is)
        if not decode:
            qkv, cache.conv[i] = slots.conv1d_prefill(qkv, L["conv_w"])
            o, cache.ssm[i] = slots.gdn_prefill(qkv.contiguous(), a, b, L["A_log"], L["dt_bias"])
        else:
            q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], L["conv_w"])
            o = slots.gdn_decode(q1.contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(), L["A_log"], L["dt_bias"],
                                 cache.ssm[i])
        y = slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
        return F.linear(y.reshape(B, T, -1), L["out"])

    def _attn(self, i, L, x, cache, cos, sin, pos0, decode):
        d = self.dims
        B, T, _ = x.shape
        qg = F.linear(x, L["q"]).view(B, T, d.n_heads, 2 * d.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
        k = rmsnorm_zc(F.linear(x, L["k"]).view(B, T, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
        v = F.linear(x, L["v"]).view(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        cache.k[i][:, :, pos0:pos0 + T] = k
        cache.v[i][:, :, pos0:pos0 + T] = v
        K, V = cache.k[i][:, :, :pos0 + T], cache.v[i][:, :, :pos0 + T]
        out = F.scaled_dot_product_attention(q, K, V, is_causal=not decode, enable_gqa=True, scale=d.head_dim ** -0.5)
        out = out.transpose(1, 2).reshape(B, T, -1)
        out = out * torch.sigmoid(gate)
        return F.linear(out, L["o"])

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def generate(self, ids: torch.Tensor, n_new: int, slots, max_len: int | None = None):
        """Greedy decoding. Returns (tokens [B, n_new], per-step logits list)."""
        B, T = ids.shape
        cache = self.new_cache(B, max_len or T + n_new)
        logits = self.forward(ids, cache, slots)
        out, all_logits = [], [logits[:, -1].float()]
        for _ in range(n_new):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out.append(nxt)
            if len(out) == n_new:
                break
            logits = self.forward(nxt, cache, slots)
            all_logits.append(logits[:, -1].float())
        return torch.cat(out, dim=1), all_logits
