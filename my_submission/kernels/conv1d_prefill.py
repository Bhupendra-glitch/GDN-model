"""Fused Triton kernel for conv1d_prefill:
    y[b, t, c] = silu(sum_{j=0..K-1} weight[c, j] * x[b, t - K + 1 + j, c])
    conv_state[b, c, j] = x[b, T - K + j, c]   (0 where T - K + j < 0, exact bf16)

For K == 4:
- Each program processes a tile of CHUNK_T time steps x BLOCK_C channels for one sequence.
- Uses a 4-element sliding register window (x0, x1, x2, x3) along T so each token is loaded
  from DRAM once (plus a 3-token halo per CHUNK_T), with zero fp32 padded intermediates.
- The final CHUNK_T block writes conv_state[b, c, 0..3] as a single coalesced uint64 store.
"""
import torch
import triton
import triton.language as tl

from gdnbench import reference


@triton.jit
def _conv1d_prefill_k4_kernel(
    X_ptr,
    X_u16_ptr,
    W_ptr,
    Y_ptr,
    State_u64_ptr,
    T,
    C,
    CHUNK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_b = tl.program_id(2)

    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < C

    # Load weights [BLOCK_C, 4] as uint64 (evict_last across T and B)
    w_u64 = tl.load(W_ptr + c, mask=c_mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w0 = (w_u64.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    w1 = (w_u64.to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    w2 = ((w_u64 >> 16).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    w3 = ((w_u64 >> 32).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)

    t0 = pid_t * CHUNK_T
    base_b = pid_b * T * C + c

    # Preload 3-token halo before t0
    t_m3 = t0 - 3
    t_m2 = t0 - 2
    t_m1 = t0 - 1
    x0 = tl.load(X_ptr + base_b + t_m3 * C, mask=c_mask & (t_m3 >= 0), other=0.0).to(tl.float32)
    x1 = tl.load(X_ptr + base_b + t_m2 * C, mask=c_mask & (t_m2 >= 0), other=0.0).to(tl.float32)
    x2 = tl.load(X_ptr + base_b + t_m1 * C, mask=c_mask & (t_m1 >= 0), other=0.0).to(tl.float32)

    t_end = tl.minimum(t0 + CHUNK_T, T)
    for t_idx in range(t0, t_end):
        row_ptr = base_b + t_idx * C
        x3 = tl.load(X_ptr + row_ptr, mask=c_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        y = acc * tl.sigmoid(acc)
        tl.store(Y_ptr + row_ptr, y.to(Y_ptr.dtype.element_ty), mask=c_mask)
        x0 = x1
        x1 = x2
        x2 = x3

    # Last chunk in sequence writes exact bf16 conv_state[b, c, 0..3] via one uint64 store
    if t0 + CHUNK_T >= T:
        s0 = tl.load(X_u16_ptr + base_b + (T - 4) * C, mask=c_mask & (T >= 4), other=0).to(tl.uint64)
        s1 = tl.load(X_u16_ptr + base_b + (T - 3) * C, mask=c_mask & (T >= 3), other=0).to(tl.uint64)
        s2 = tl.load(X_u16_ptr + base_b + (T - 2) * C, mask=c_mask & (T >= 2), other=0).to(tl.uint64)
        s3 = tl.load(X_u16_ptr + base_b + (T - 1) * C, mask=c_mask & (T >= 1), other=0).to(tl.uint64)
        state_u64 = s0 | (s1 << 16) | (s2 << 32) | (s3 << 48)
        tl.store(State_u64_ptr + pid_b * C + c, state_u64, mask=c_mask)


def conv1d_prefill(x: torch.Tensor, weight: torch.Tensor):
    """Fused conv1d_prefill: returns (y [B,T,C], conv_state [B,C,K])."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape [B, T, C], got {tuple(x.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must have shape [C, K], got {tuple(weight.shape)}")
    B, T, C = x.shape
    K = weight.shape[1]
    if weight.shape[0] != C:
        raise ValueError(f"weight channels ({weight.shape[0]}) must match x channels ({C})")
    if K <= 0:
        raise ValueError("weight kernel width K must be positive")

    if (
        K == 4
        and B > 0
        and T > 0
        and C > 0
        and x.is_cuda
        and weight.is_cuda
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.data_ptr() % 8 == 0
    ):
        y = torch.empty_like(x)
        conv_state = torch.empty(B, C, K, device=x.device, dtype=x.dtype)
        if conv_state.data_ptr() % 8 == 0:
            x_u16 = x.view(torch.uint16)
            w_u64 = weight.view(torch.uint64).view(C)
            s_u64 = conv_state.view(torch.uint64).view(B, C)

            if B * T <= 256:
                CHUNK_T, BLOCK_C, num_warps = 32, 128, 2
            else:
                CHUNK_T, BLOCK_C, num_warps = 32, 128, 4

            grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(T, CHUNK_T), B)
            _conv1d_prefill_k4_kernel[grid](
                x,
                x_u16,
                w_u64,
                y,
                s_u64,
                T,
                C,
                CHUNK_T=CHUNK_T,
                BLOCK_C=BLOCK_C,
                num_warps=num_warps,
            )
            return y, conv_state

    return reference.conv1d_prefill(x, weight)
