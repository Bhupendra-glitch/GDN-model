"""Fused Triton kernel for gdn_decode:
    1. L2-normalize q and k (with q scaled by 1/sqrt(D)), compute g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b).
    2. Decay state:  S <- exp(g) * S
    3. Delta update: kv = S^T @ k_hat; delta = beta * (v - kv); S <- S + k_hat[:, None] * delta[None, :]
    4. Readout:      o = S^T @ q_hat

Key optimization:
- Columns j (value dimension) of S[k, j] are completely independent.
- Tiling along v by BLOCK_V (16 or 32) reads/writes S[128, BLOCK_V] in fp32 ONCE per call,
  eliminating 7 DRAM passes and ~15 eager PyTorch kernels, while creating B * H * (D / BLOCK_V)
  thread blocks so even B=1 (128+ blocks) saturates all SMs.
"""
import torch
import triton
import triton.language as tl

from gdnbench import reference


@triton.jit
def _gdn_decode_kernel(
    QKV_ptr,
    A_ptr,
    B_ptr,
    A_log_ptr,
    Dt_bias_ptr,
    S_ptr,
    O_ptr,
    H,
    D: tl.constexpr,
    BLOCK_V: tl.constexpr,
    L2_EPS: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    b_idx = pid_bh // H
    h_idx = pid_bh % H
    C = 3 * H * D

    k_offs = tl.arange(0, D)
    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < D

    qkv_base = b_idx * C
    q_raw = tl.load(QKV_ptr + qkv_base + h_idx * D + k_offs, eviction_policy="evict_last").to(tl.float32)
    k_raw = tl.load(QKV_ptr + qkv_base + H * D + h_idx * D + k_offs, eviction_policy="evict_last").to(tl.float32)
    v_val = tl.load(QKV_ptr + qkv_base + 2 * H * D + h_idx * D + v_offs, mask=v_mask, other=0.0).to(tl.float32)

    # L2-normalize q (scaled by 1/sqrt(D)) and k in fp32
    q_hat = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw) + L2_EPS) * INV_SQRT_D
    k_hat = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw) + L2_EPS)

    # Gates: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
    a_val = tl.load(A_ptr + pid_bh).to(tl.float32)
    b_val = tl.load(B_ptr + pid_bh).to(tl.float32)
    A_log_val = tl.load(A_log_ptr + h_idx).to(tl.float32)
    dt_val = tl.load(Dt_bias_ptr + h_idx).to(tl.float32)

    x_sp = a_val + dt_val
    # Overflow-safe softplus(x) = max(x, 0) + log(1 + exp(-|x|))
    softplus_x = tl.maximum(x_sp, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x_sp)))
    decay = tl.exp(-tl.exp(A_log_val) * softplus_x)
    beta = tl.sigmoid(b_val)

    # Load S[:, v_offs] once
    s_offs = pid_bh * D * D + k_offs[:, None] * D + v_offs[None, :]
    s_mask = v_mask[None, :]
    S = tl.load(S_ptr + s_offs, mask=s_mask, other=0.0, eviction_policy="evict_first")

    # 1. Decay
    S = S * decay
    # 2. Delta rule update
    kv = tl.sum(S * k_hat[:, None], axis=0)
    delta = (v_val - kv) * beta
    S = S + k_hat[:, None] * delta[None, :]
    # Store updated fp32 state once
    tl.store(S_ptr + s_offs, S, mask=s_mask)

    # 3. Output from updated state
    o_val = tl.sum(S * q_hat[:, None], axis=0)
    tl.store(O_ptr + pid_bh * D + v_offs, o_val.to(O_ptr.dtype.element_ty), mask=v_mask)


def gdn_decode(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    """Fused gdn_decode updating state [B, H, D, D] in place and returning o [B, H, D]."""
    if qkv.ndim != 2:
        raise ValueError(f"qkv must have shape [B, 3*H*D], got {tuple(qkv.shape)}")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must have shape [B, H]")
    if A_log.ndim != 1 or dt_bias.ndim != 1:
        raise ValueError("A_log and dt_bias must have shape [H]")
    B = qkv.shape[0]
    H = A_log.numel()
    if H <= 0 or qkv.shape[-1] % (3 * H) != 0:
        raise ValueError("qkv width must be a positive multiple of 3 * number of heads")
    D = qkv.shape[-1] // (3 * H)
    if D <= 0:
        raise ValueError("qkv head dimension D must be positive")
    expected_gate_shape = (B, H)
    if tuple(a.shape) != expected_gate_shape or tuple(b.shape) != expected_gate_shape:
        raise ValueError(f"a and b must both have shape {expected_gate_shape}")
    if dt_bias.shape != A_log.shape:
        raise ValueError("dt_bias shape must match A_log shape")
    if tuple(state.shape) != (B, H, D, D):
        raise ValueError(f"state must have shape {(B, H, D, D)}, got {tuple(state.shape)}")
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        not (qkv.is_cuda and a.is_cuda and b.is_cuda and A_log.is_cuda and dt_bias.is_cuda and state.is_cuda)
        or not (
            qkv.is_contiguous()
            and a.is_contiguous()
            and b.is_contiguous()
            and A_log.is_contiguous()
            and dt_bias.is_contiguous()
            and state.is_contiguous()
        )
        or B <= 0
        or D <= 0
        or (D & (D - 1)) != 0
        or qkv.dtype not in supported_dtypes
        or state.dtype != torch.float32
    ):
        return reference.gdn_decode(qkv, a, b, A_log, dt_bias, state)
    o = torch.empty((B, H, D), device=qkv.device, dtype=qkv.dtype)

    if B <= 64:
        BLOCK_V, num_warps = 32, 4
    else:
        BLOCK_V, num_warps = 32, 2

    grid = (B * H, triton.cdiv(D, BLOCK_V))
    _gdn_decode_kernel[grid](
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        o,
        H,
        D=D,
        BLOCK_V=BLOCK_V,
        L2_EPS=1e-6,
        INV_SQRT_D=D ** -0.5,
        num_warps=num_warps,
    )
    return o
