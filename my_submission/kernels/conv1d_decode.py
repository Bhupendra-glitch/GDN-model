"""Fused Triton kernel for conv1d_decode:
    conv_state <- [conv_state[..., 1:], x]     (in place, exact bf16 copy)
    y[b, c] = silu(sum_j weight[c, j] * conv_state_new[b, c, j])

Fast path (K == 4): treats each [4] bf16 row of conv_state and weight as a
64-bit word (uint64) so loads/stores are 100% coalesced across channels C,
shifts the state with a single 64-bit shift+OR, and unpacks bf16 -> fp32 in
registers via bit shifts (no strided loads or shared memory).
"""
import torch
import triton
import triton.language as tl

from gdnbench import reference


@triton.jit
def _conv1d_decode_k4_kernel(
    X_ptr,
    S_ptr,
    W_ptr,
    Y_ptr,
    B,
    C,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C

    # Load weights [BLOCK_C, 4] as uint64 (evict_last so shared across batch B)
    w_u64 = tl.load(W_ptr + c, mask=mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w0 = (w_u64.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    w1 = (w_u64.to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    w2 = ((w_u64 >> 16).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    w3 = ((w_u64 >> 32).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)

    # Load old state [BLOCK_C, 4] as uint64 and new token x [BLOCK_C] as uint16
    s_offs = pid_b * C + c
    x_offs = pid_b * C + c
    s_u64 = tl.load(S_ptr + s_offs, mask=mask, other=0).to(tl.uint64)
    x_u16 = tl.load(X_ptr + x_offs, mask=mask, other=0).to(tl.uint16)

    # Exact in-place left shift by 1 bf16 element and append x_u16
    new_u64 = (s_u64 >> 16) | (x_u16.to(tl.uint64) << 48)
    tl.store(S_ptr + s_offs, new_u64, mask=mask)

    # Unpack [s1, s2, s3, x] to fp32
    s1 = (s_u64.to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    s2 = ((s_u64 >> 16).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    s3 = ((s_u64 >> 32).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    s4 = (x_u16.to(tl.uint32) << 16).to(tl.float32, bitcast=True)

    acc = s1 * w0 + s2 * w1 + s3 * w2 + s4 * w3
    y = acc * tl.sigmoid(acc)
    tl.store(Y_ptr + x_offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _conv1d_decode_k4_batch_kernel(
    X_ptr,
    S_ptr,
    W_ptr,
    Y_ptr,
    B,
    C,
    BLOCK_C: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    c_mask = c < C
    b_mask = b < B
    mask = b_mask[:, None] & c_mask[None, :]

    # Load weights once for all BLOCK_B sequences
    w_u64 = tl.load(W_ptr + c, mask=c_mask, other=0, eviction_policy="evict_last").to(tl.uint64)
    w0 = (w_u64.to(tl.uint32) << 16).to(tl.float32, bitcast=True)[None, :]
    w1 = (w_u64.to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)[None, :]
    w2 = ((w_u64 >> 16).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)[None, :]
    w3 = ((w_u64 >> 32).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)[None, :]

    offs = b[:, None] * C + c[None, :]
    s_u64 = tl.load(S_ptr + offs, mask=mask, other=0).to(tl.uint64)
    x_u16 = tl.load(X_ptr + offs, mask=mask, other=0).to(tl.uint16)

    new_u64 = (s_u64 >> 16) | (x_u16.to(tl.uint64) << 48)
    tl.store(S_ptr + offs, new_u64, mask=mask)

    s1 = (s_u64.to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    s2 = ((s_u64 >> 16).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    s3 = ((s_u64 >> 32).to(tl.uint32) & 0xFFFF0000).to(tl.float32, bitcast=True)
    s4 = (x_u16.to(tl.uint32) << 16).to(tl.float32, bitcast=True)

    acc = s1 * w0 + s2 * w1 + s3 * w2 + s4 * w3
    y = acc * tl.sigmoid(acc)
    tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _conv1d_decode_generic_kernel(
    X_ptr,
    S_ptr,
    W_ptr,
    Y_ptr,
    B,
    C,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C

    s_base = S_ptr + pid_b * C * K + c * K
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(K - 1):
        v = tl.load(s_base + j + 1, mask=mask, other=0.0)
        tl.store(s_base + j, v, mask=mask)
        w = tl.load(W_ptr + c * K + j, mask=mask, other=0.0).to(tl.float32)
        acc += v.to(tl.float32) * w
    xv = tl.load(X_ptr + pid_b * C + c, mask=mask, other=0.0)
    tl.store(s_base + K - 1, xv.to(S_ptr.dtype.element_ty), mask=mask)
    w_last = tl.load(W_ptr + c * K + K - 1, mask=mask, other=0.0).to(tl.float32)
    acc += xv.to(tl.float32) * w_last
    y = acc * tl.sigmoid(acc)
    tl.store(Y_ptr + pid_b * C + c, y.to(Y_ptr.dtype.element_ty), mask=mask)


def conv1d_decode(x: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Fused conv1d_decode with in-place state update."""
    if x.ndim != 2:
        raise ValueError(f"x must have shape [B, C], got {tuple(x.shape)}")
    if conv_state.ndim != 3:
        raise ValueError(f"conv_state must have shape [B, C, K], got {tuple(conv_state.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must have shape [C, K], got {tuple(weight.shape)}")
    B, C = x.shape
    K = weight.shape[1]
    if tuple(conv_state.shape) != (B, C, K):
        raise ValueError(
            f"conv_state shape {tuple(conv_state.shape)} must match {(B, C, K)}"
        )
    if weight.shape[0] != C:
        raise ValueError(f"weight channels ({weight.shape[0]}) must match x channels ({C})")
    if K <= 0:
        raise ValueError("weight kernel width K must be positive")
    if (
        not (x.is_cuda and conv_state.is_cuda and weight.is_cuda)
        or not (x.is_contiguous() and conv_state.is_contiguous() and weight.is_contiguous())
        or B <= 0
        or C <= 0
        or K <= 0
    ):
        return reference.conv1d_decode(x, conv_state, weight)
    y = torch.empty_like(x)

    if (
        K == 4
        and x.dtype == torch.bfloat16
        and conv_state.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and conv_state.data_ptr() % 8 == 0
        and weight.data_ptr() % 8 == 0
    ):
        x_u16 = x.view(torch.uint16)
        s_u64 = conv_state.view(torch.uint64).view(B, C)
        w_u64 = weight.view(torch.uint64).view(C)

        if B == 1:
            BLOCK_C = 128
            _conv1d_decode_k4_kernel[(triton.cdiv(C, BLOCK_C), 1)](
                x_u16, s_u64, w_u64, y, B, C, BLOCK_C=BLOCK_C, num_warps=1
            )
        elif B <= 32:
            BLOCK_C, BLOCK_B = 256, 1
            _conv1d_decode_k4_batch_kernel[(triton.cdiv(C, BLOCK_C), triton.cdiv(B, BLOCK_B))](
                x_u16, s_u64, w_u64, y, B, C, BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B, num_warps=2
            )
        else:
            BLOCK_C, BLOCK_B = 64, 4
            _conv1d_decode_k4_batch_kernel[(triton.cdiv(C, BLOCK_C), triton.cdiv(B, BLOCK_B))](
                x_u16, s_u64, w_u64, y, B, C, BLOCK_C=BLOCK_C, BLOCK_B=BLOCK_B, num_warps=1
            )
        return y

    BLOCK_C = 512
    _conv1d_decode_generic_kernel[(triton.cdiv(C, BLOCK_C), B)](
        x, conv_state, weight, y, B, C, K=K, BLOCK_C=BLOCK_C, num_warps=4
    )
    return y
