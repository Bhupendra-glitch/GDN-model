"""Fused chunkwise Triton kernels for gdn_prefill (CHUNK = 64).

Pipeline (6 kernel launches for any sequence length T):
  1. _gdn_prefill_prep_kernel: fused q/k L2-norm, q scaling, g = -exp(A_log)*softplus(a+dt_bias),
     chunkwise inclusive cumsum gc, beta = sigmoid(b), and layout transpose [B,T,C] -> [B,H,T_pad,D].
  2. _chunk_kkt_kernel: computes strictly lower-triangular intra-chunk matrix A [B,H,n,64,64] fp32.
  3. _solve_tril_64x64_kernel: exact 4x16x16 block inversion of (I + A) -> T_inv [B,H,n,64,64] bf16,
     replacing slow torch.linalg.solve_triangular.
  4. _chunk_uw_kernel: Tensor-Core matmuls u = T_inv @ (v*beta), w = T_inv @ (k*beta*exp(gc)).
  5. _chunk_fwd_h_kernel: persistent sequential recurrence across chunks keeping S[128, BLOCK_V]
     in fp32 registers (zero intermediate DRAM writes of S), emitting h_states, vn, and final S.
  6. _chunk_fwd_o_kernel: parallel across all chunks, computing o = qd @ h + ((q @ k^T) * decay) @ vn
     directly into [B, T, H, D] bf16 output.
"""
import math

import torch
import triton
import triton.language as tl

from gdnbench import reference


@triton.jit
def _gdn_prefill_prep_kernel(
    QKV_ptr,
    A_ptr,
    B_ptr,
    A_log_ptr,
    Dt_bias_ptr,
    Q_out,
    K_out,
    V_out,
    GC_out,
    Beta_out,
    T,
    T_pad,
    H,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    L2_EPS: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H
    h_idx = pid_bh % H
    C = 3 * H * D

    t_offs = pid_t * CHUNK + tl.arange(0, CHUNK)
    d_offs = tl.arange(0, D)
    t_mask = t_offs < T
    mask_2d = t_mask[:, None]

    # Input offsets in [B, T, C]
    in_base = b_idx * T * C + t_offs[:, None] * C + h_idx * D + d_offs[None, :]
    out_base = pid_bh * T_pad * D + t_offs[:, None] * D + d_offs[None, :]

    q_raw = tl.load(QKV_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) + L2_EPS) * INV_SQRT_D
    q_hat = tl.where(mask_2d, q_raw * q_inv[:, None], 0.0)
    tl.store(Q_out + out_base, q_hat.to(Q_out.dtype.element_ty))

    k_raw = tl.load(QKV_ptr + in_base + H * D, mask=mask_2d, other=0.0).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + L2_EPS)
    k_hat = tl.where(mask_2d, k_raw * k_inv[:, None], 0.0)
    tl.store(K_out + out_base, k_hat.to(K_out.dtype.element_ty))

    v_raw = tl.load(QKV_ptr + in_base + 2 * H * D, mask=mask_2d, other=0.0)
    tl.store(V_out + out_base, v_raw)

    # Gates [CHUNK]
    ab_offs = (b_idx * T + t_offs) * H + h_idx
    a_val = tl.load(A_ptr + ab_offs, mask=t_mask, other=0.0).to(tl.float32)
    b_val = tl.load(B_ptr + ab_offs, mask=t_mask, other=0.0).to(tl.float32)
    A_log_val = tl.load(A_log_ptr + h_idx).to(tl.float32)
    dt_val = tl.load(Dt_bias_ptr + h_idx).to(tl.float32)

    x_sp = a_val + dt_val
    softplus_x = tl.maximum(x_sp, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x_sp)))
    g_val = tl.where(t_mask, -tl.exp(A_log_val) * softplus_x, 0.0)
    gc_val = tl.cumsum(g_val, axis=0)
    beta_val = tl.where(t_mask, tl.sigmoid(b_val), 0.0)

    s_out_offs = pid_bh * T_pad + t_offs
    tl.store(GC_out + s_out_offs, gc_val)
    tl.store(Beta_out + s_out_offs, beta_val)


@triton.jit
def _chunk_kkt_kernel(
    K_ptr,
    GC_ptr,
    Beta_ptr,
    A_out,
    T_pad,
    n_chunks,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)

    t_offs = pid_t * CHUNK + tl.arange(0, CHUNK)
    d_offs = tl.arange(0, D)

    k = tl.load(K_ptr + pid_bh * T_pad * D + t_offs[:, None] * D + d_offs[None, :])
    gc = tl.load(GC_ptr + pid_bh * T_pad + t_offs)
    beta = tl.load(Beta_ptr + pid_bh * T_pad + t_offs)

    kk = tl.dot(k, tl.trans(k), allow_tf32=False)
    r = tl.arange(0, CHUNK)[:, None]
    c = tl.arange(0, CHUNK)[None, :]
    strict_lower = r > c
    diff = tl.where(strict_lower, gc[:, None] - gc[None, :], 0.0)
    A = tl.where(strict_lower, kk * beta[:, None] * tl.exp(diff), 0.0)

    a_offs = (pid_bh * n_chunks + pid_t) * (CHUNK * CHUNK) + r * CHUNK + c
    tl.store(A_out + a_offs, A)


@triton.jit
def _inv_16x16(L):
    """Exact forward substitution for (I + L)^{-1} on a 16x16 strictly lower-triangular matrix."""
    r = tl.arange(0, 16)[:, None]
    c = tl.arange(0, 16)[None, :]
    T = tl.where(r == c, 1.0, 0.0)
    for i in range(1, 16):
        l_row = tl.sum(tl.where(r == i, L, 0.0), axis=0)
        t_row = -tl.sum(l_row[:, None] * T, axis=0)
        t_row = tl.where(tl.arange(0, 16) == i, 1.0, t_row)
        T = tl.where(r == i, t_row[None, :], T)
    return T


@triton.jit
def _load_16x16(ptr, base, r16, c16, br: tl.constexpr, bc: tl.constexpr):
    return tl.load(ptr + base + (br * 16 + r16) * 64 + (bc * 16 + c16))


@triton.jit
def _store_16x16(ptr, base, r16, c16, br: tl.constexpr, bc: tl.constexpr, val):
    tl.store(ptr + base + (br * 16 + r16) * 64 + (bc * 16 + c16), val.to(ptr.dtype.element_ty))


@triton.jit
def _solve_tril_64x64_kernel(
    A_ptr,
    Tinv_ptr,
    n_chunks,
    CHUNK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = (pid_bh * n_chunks + pid_t) * (CHUNK * CHUNK)

    r16 = tl.arange(0, 16)[:, None]
    c16 = tl.arange(0, 16)[None, :]

    B00 = _inv_16x16(_load_16x16(A_ptr, base, r16, c16, 0, 0))
    B11 = _inv_16x16(_load_16x16(A_ptr, base, r16, c16, 1, 1))
    B22 = _inv_16x16(_load_16x16(A_ptr, base, r16, c16, 2, 2))
    B33 = _inv_16x16(_load_16x16(A_ptr, base, r16, c16, 3, 3))

    A10 = _load_16x16(A_ptr, base, r16, c16, 1, 0)
    A20 = _load_16x16(A_ptr, base, r16, c16, 2, 0)
    A21 = _load_16x16(A_ptr, base, r16, c16, 2, 1)
    A30 = _load_16x16(A_ptr, base, r16, c16, 3, 0)
    A31 = _load_16x16(A_ptr, base, r16, c16, 3, 1)
    A32 = _load_16x16(A_ptr, base, r16, c16, 3, 2)

    B10 = -tl.dot(B11, tl.dot(A10, B00, allow_tf32=False), allow_tf32=False)
    B32 = -tl.dot(B33, tl.dot(A32, B22, allow_tf32=False), allow_tf32=False)

    P20 = tl.dot(A20, B00, allow_tf32=False) + tl.dot(A21, B10, allow_tf32=False)
    P21 = tl.dot(A21, B11, allow_tf32=False)
    P30 = tl.dot(A30, B00, allow_tf32=False) + tl.dot(A31, B10, allow_tf32=False)
    P31 = tl.dot(A31, B11, allow_tf32=False)

    C20 = -tl.dot(B22, P20, allow_tf32=False)
    C21 = -tl.dot(B22, P21, allow_tf32=False)
    C30 = -(tl.dot(B32, P20, allow_tf32=False) + tl.dot(B33, P30, allow_tf32=False))
    C31 = -(tl.dot(B32, P21, allow_tf32=False) + tl.dot(B33, P31, allow_tf32=False))

    zeros = tl.zeros((16, 16), dtype=tl.float32)
    _store_16x16(Tinv_ptr, base, r16, c16, 0, 0, B00)
    _store_16x16(Tinv_ptr, base, r16, c16, 0, 1, zeros)
    _store_16x16(Tinv_ptr, base, r16, c16, 0, 2, zeros)
    _store_16x16(Tinv_ptr, base, r16, c16, 0, 3, zeros)
    _store_16x16(Tinv_ptr, base, r16, c16, 1, 0, B10)
    _store_16x16(Tinv_ptr, base, r16, c16, 1, 1, B11)
    _store_16x16(Tinv_ptr, base, r16, c16, 1, 2, zeros)
    _store_16x16(Tinv_ptr, base, r16, c16, 1, 3, zeros)
    _store_16x16(Tinv_ptr, base, r16, c16, 2, 0, C20)
    _store_16x16(Tinv_ptr, base, r16, c16, 2, 1, C21)
    _store_16x16(Tinv_ptr, base, r16, c16, 2, 2, B22)
    _store_16x16(Tinv_ptr, base, r16, c16, 2, 3, zeros)
    _store_16x16(Tinv_ptr, base, r16, c16, 3, 0, C30)
    _store_16x16(Tinv_ptr, base, r16, c16, 3, 1, C31)
    _store_16x16(Tinv_ptr, base, r16, c16, 3, 2, B32)
    _store_16x16(Tinv_ptr, base, r16, c16, 3, 3, B33)


@triton.jit
def _chunk_uw_kernel(
    Tinv_ptr,
    K_ptr,
    V_ptr,
    GC_ptr,
    Beta_ptr,
    U_out,
    W_out,
    T_pad,
    n_chunks,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)

    t_offs = pid_t * CHUNK + tl.arange(0, CHUNK)
    d_offs = tl.arange(0, D)
    r = tl.arange(0, CHUNK)[:, None]
    c = tl.arange(0, CHUNK)[None, :]

    t_inv = tl.load(Tinv_ptr + (pid_bh * n_chunks + pid_t) * (CHUNK * CHUNK) + r * CHUNK + c)
    kv_offs = pid_bh * T_pad * D + t_offs[:, None] * D + d_offs[None, :]
    k = tl.load(K_ptr + kv_offs).to(tl.float32)
    v = tl.load(V_ptr + kv_offs).to(tl.float32)

    gc = tl.load(GC_ptr + pid_bh * T_pad + t_offs)
    beta = tl.load(Beta_ptr + pid_bh * T_pad + t_offs)

    vb = (v * beta[:, None]).to(Tinv_ptr.dtype.element_ty)
    kb = (k * (beta * tl.exp(gc))[:, None]).to(Tinv_ptr.dtype.element_ty)

    u = tl.dot(t_inv, vb, allow_tf32=False)
    w = tl.dot(t_inv, kb, allow_tf32=False)

    tl.store(U_out + kv_offs, u.to(U_out.dtype.element_ty))
    tl.store(W_out + kv_offs, w.to(W_out.dtype.element_ty))


@triton.jit
def _chunk_fwd_h_kernel(
    K_ptr,
    U_ptr,
    W_ptr,
    GC_ptr,
    H_out,
    VN_out,
    S_final_out,
    T_pad,
    n_chunks,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    k_offs = tl.arange(0, D)
    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    c_offs = tl.arange(0, CHUNK)

    S = tl.zeros((D, BLOCK_V), dtype=tl.float32)

    for i in range(0, n_chunks):
        t_offs = i * CHUNK + c_offs
        h_offs = (pid_bh * n_chunks + i) * D * D + k_offs[:, None] * D + v_offs[None, :]
        tl.store(H_out + h_offs, S.to(H_out.dtype.element_ty))

        w_offs = pid_bh * T_pad * D + t_offs[:, None] * D + k_offs[None, :]
        uv_offs = pid_bh * T_pad * D + t_offs[:, None] * D + v_offs[None, :]

        w_i = tl.load(W_ptr + w_offs)
        u_i = tl.load(U_ptr + uv_offs).to(tl.float32)
        k_i = tl.load(K_ptr + w_offs).to(tl.float32)
        gc_i = tl.load(GC_ptr + pid_bh * T_pad + t_offs)
        gc_last = tl.load(GC_ptr + pid_bh * T_pad + i * CHUNK + CHUNK - 1)

        vn = u_i - tl.dot(w_i, S.to(w_i.dtype), allow_tf32=False)
        tl.store(VN_out + uv_offs, vn.to(VN_out.dtype.element_ty))

        kd = (k_i * tl.exp(gc_last - gc_i)[:, None]).to(w_i.dtype)
        S = S * tl.exp(gc_last) + tl.dot(tl.trans(kd), vn.to(w_i.dtype), allow_tf32=False)

    s_fin_offs = pid_bh * D * D + k_offs[:, None] * D + v_offs[None, :]
    tl.store(S_final_out + s_fin_offs, S)


@triton.jit
def _chunk_fwd_o_kernel(
    Q_ptr,
    K_ptr,
    VN_ptr,
    GC_ptr,
    H_ptr,
    O_out,
    T,
    T_pad,
    H,
    n_chunks,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_v = tl.program_id(2)

    b_idx = pid_bh // H
    h_idx = pid_bh % H

    c_offs = tl.arange(0, CHUNK)
    t_offs = pid_t * CHUNK + c_offs
    k_offs = tl.arange(0, D)
    v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)

    q_offs = pid_bh * T_pad * D + t_offs[:, None] * D + k_offs[None, :]
    q_i = tl.load(Q_ptr + q_offs)
    k_i = tl.load(K_ptr + q_offs)
    gc_i = tl.load(GC_ptr + pid_bh * T_pad + t_offs)

    h_i = tl.load(H_ptr + (pid_bh * n_chunks + pid_t) * D * D + k_offs[:, None] * D + v_offs[None, :])
    vn_i = tl.load(VN_ptr + pid_bh * T_pad * D + t_offs[:, None] * D + v_offs[None, :])

    qd_i = (q_i.to(tl.float32) * tl.exp(gc_i)[:, None]).to(q_i.dtype)
    o_inter = tl.dot(qd_i, h_i, allow_tf32=False)

    qk = tl.dot(q_i, tl.trans(k_i), allow_tf32=False)
    r = c_offs[:, None]
    c = c_offs[None, :]
    lower = r >= c
    diff = tl.where(lower, gc_i[:, None] - gc_i[None, :], 0.0)
    attn = tl.where(lower, qk * tl.exp(diff), 0.0).to(q_i.dtype)

    o_i = o_inter + tl.dot(attn, vn_i, allow_tf32=False)

    t_mask = t_offs < T
    out_offs = ((b_idx * T + t_offs[:, None]) * H + h_idx) * D + v_offs[None, :]
    tl.store(O_out + out_offs, o_i.to(O_out.dtype.element_ty), mask=t_mask[:, None])


def _gdn_prefill_impl(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    release_scratch: bool,
):
    """Run the chunkwise prefill with optional early release of consumed scratch."""
    if qkv.ndim != 3:
        raise ValueError(f"qkv must have shape [B, T, 3*H*D], got {tuple(qkv.shape)}")
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("a and b must have shape [B, T, H]")
    if A_log.ndim != 1 or dt_bias.ndim != 1:
        raise ValueError("A_log and dt_bias must have shape [H]")
    B, T, _ = qkv.shape
    H = A_log.numel()
    if H <= 0 or qkv.shape[-1] % (3 * H) != 0:
        raise ValueError("qkv width must be a positive multiple of 3 * number of heads")
    D = qkv.shape[-1] // (3 * H)
    expected_gate_shape = (B, T, H)
    if tuple(a.shape) != expected_gate_shape or tuple(b.shape) != expected_gate_shape:
        raise ValueError(f"a and b must both have shape {expected_gate_shape}")
    if dt_bias.shape != A_log.shape:
        raise ValueError("dt_bias shape must match A_log shape")
    if D <= 0:
        raise ValueError("qkv head dimension D must be positive")
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (
        not (qkv.is_cuda and a.is_cuda and b.is_cuda and A_log.is_cuda and dt_bias.is_cuda)
        or not (
            qkv.is_contiguous()
            and a.is_contiguous()
            and b.is_contiguous()
            and A_log.is_contiguous()
            and dt_bias.is_contiguous()
        )
        or B <= 0
        or T <= 0
        or D < 32
        or D % 32 != 0
        or (D & (D - 1)) != 0
        or qkv.dtype not in supported_dtypes
    ):
        return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    CHUNK = 64
    n_chunks = triton.cdiv(T, CHUNK)
    T_pad = n_chunks * CHUNK
    dev = qkv.device
    dt = qkv.dtype

    q_buf = torch.empty((B, H, T_pad, D), device=dev, dtype=dt)
    k_buf = torch.empty((B, H, T_pad, D), device=dev, dtype=dt)
    v_buf = torch.empty((B, H, T_pad, D), device=dev, dtype=dt)
    gc_buf = torch.empty((B, H, T_pad), device=dev, dtype=torch.float32)
    beta_buf = torch.empty((B, H, T_pad), device=dev, dtype=torch.float32)

    _gdn_prefill_prep_kernel[(n_chunks, B * H)](
        qkv, a, b, A_log, dt_bias,
        q_buf, k_buf, v_buf, gc_buf, beta_buf,
        T, T_pad, H,
        D=D, CHUNK=CHUNK, L2_EPS=1e-6, INV_SQRT_D=D ** -0.5,
        num_warps=4,
    )

    A_buf = torch.empty((B, H, n_chunks, CHUNK, CHUNK), device=dev, dtype=torch.float32)
    _chunk_kkt_kernel[(n_chunks, B * H)](
        k_buf, gc_buf, beta_buf, A_buf,
        T_pad, n_chunks, D=D, CHUNK=CHUNK,
        num_warps=4,
    )

    Tinv_buf = torch.empty((B, H, n_chunks, CHUNK, CHUNK), device=dev, dtype=dt)
    _solve_tril_64x64_kernel[(n_chunks, B * H)](
        A_buf, Tinv_buf, n_chunks, CHUNK=CHUNK,
        num_warps=4,
    )
    if release_scratch:
        del A_buf

    u_buf = torch.empty((B, H, T_pad, D), device=dev, dtype=dt)
    w_buf = torch.empty((B, H, T_pad, D), device=dev, dtype=dt)
    _chunk_uw_kernel[(n_chunks, B * H)](
        Tinv_buf, k_buf, v_buf, gc_buf, beta_buf, u_buf, w_buf,
        T_pad, n_chunks, D=D, CHUNK=CHUNK,
        num_warps=4,
    )
    if release_scratch:
        del Tinv_buf, v_buf, beta_buf

    BLOCK_V = 32
    h_buf = torch.empty((B, H, n_chunks, D, D), device=dev, dtype=dt)
    vn_buf = torch.empty((B, H, T_pad, D), device=dev, dtype=dt)
    state = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
    _chunk_fwd_h_kernel[(B * H, D // BLOCK_V)](
        k_buf, u_buf, w_buf, gc_buf, h_buf, vn_buf, state,
        T_pad, n_chunks, D=D, CHUNK=CHUNK, BLOCK_V=BLOCK_V,
        num_warps=4, num_stages=1,
    )
    if release_scratch:
        del u_buf, w_buf

    o = torch.empty((B, T, H, D), device=dev, dtype=dt)
    _chunk_fwd_o_kernel[(n_chunks, B * H, D // BLOCK_V)](
        q_buf, k_buf, vn_buf, gc_buf, h_buf, o,
        T, T_pad, H, n_chunks, D=D, CHUNK=CHUNK, BLOCK_V=BLOCK_V,
        num_warps=4, num_stages=2,
    )
    if release_scratch:
        del q_buf, k_buf, gc_buf, h_buf, vn_buf
    return o, state


def gdn_prefill_baseline(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
):
    """Baseline lifetime variant retained for correctness and memory A/B comparisons."""
    return _gdn_prefill_impl(qkv, a, b, A_log, dt_bias, release_scratch=False)


def gdn_prefill(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
):
    """Run chunkwise GDN prefill and release consumed scratch references early."""
    return _gdn_prefill_impl(qkv, a, b, A_log, dt_bias, release_scratch=True)
