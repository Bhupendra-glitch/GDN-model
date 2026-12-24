"""Fused Triton kernel for gated_rmsnorm:
    y = weight * (x / sqrt(mean(x^2) + eps)) * silu(z)

Inputs:
    x, z:   [N, D] contiguous bf16 (or fp16/fp32)
    weight: [D] contiguous fp32
    eps:    Python float
Output:
    y:      [N, D] same shape and dtype as x
"""
import torch
import triton
import triton.language as tl

from gdnbench import reference


@triton.jit
def _gated_rmsnorm_kernel(
    X_ptr,
    Z_ptr,
    W_ptr,
    Y_ptr,
    N,
    eps,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALL_D_VALID: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < N

    if ALL_D_VALID:
        w = tl.load(W_ptr + cols, eviction_policy="evict_last").to(tl.float32)
        mask = row_mask[:, None]
    else:
        col_mask = cols < D
        w = tl.load(W_ptr + cols, mask=col_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        mask = row_mask[:, None] & col_mask[None, :]

    offs = rows[:, None] * D + cols[None, :]
    x = tl.load(X_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    z = tl.load(Z_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    mean_sq = tl.sum(x * x, axis=1) * (1.0 / D)
    rstd = tl.rsqrt(mean_sq + eps)
    silu_z = z * tl.sigmoid(z)
    out = (x * rstd[:, None]) * w[None, :] * silu_z
    tl.store(Y_ptr + offs, out.to(Y_ptr.dtype.element_ty), mask=mask)


def gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused gated RMSNorm: y = weight * (x / sqrt(mean(x^2) + eps)) * silu(z)."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [N, D], got {tuple(x.shape)}")
    if z.shape != x.shape:
        raise ValueError(f"z shape {tuple(z.shape)} must match x shape {tuple(x.shape)}")
    if weight.ndim != 1 or weight.shape[0] != x.shape[1]:
        raise ValueError(f"weight must have shape [{x.shape[1]}], got {tuple(weight.shape)}")
    N, D = x.shape
    if N == 0 or D == 0:
        return torch.empty_like(x)
    if (
        not (x.is_cuda and z.is_cuda and weight.is_cuda)
        or not (x.is_contiguous() and z.is_contiguous() and weight.is_contiguous())
    ):
        return reference.gated_rmsnorm(x, z, weight, eps)
    y = torch.empty_like(x)
    BLOCK_D = triton.next_power_of_2(D)
    all_d_valid = BLOCK_D == D

    if N <= 64:
        BLOCK_R, num_warps = 2, 1
    elif N <= 8192:
        BLOCK_R, num_warps = 16, 4
    elif N <= 131072:
        BLOCK_R, num_warps = 16, 2
    else:
        BLOCK_R, num_warps = 1, 4

    grid = (triton.cdiv(N, BLOCK_R),)
    _gated_rmsnorm_kernel[grid](
        x,
        z,
        weight,
        y,
        N,
        eps,
        D=D,
        BLOCK_R=BLOCK_R,
        BLOCK_D=BLOCK_D,
        ALL_D_VALID=all_d_valid,
        num_warps=num_warps,
    )
    return y
