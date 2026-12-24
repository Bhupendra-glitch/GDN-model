# Kernel Validation Report — `conv1d_prefill`

**Source:** `my_submission/kernels/conv1d_prefill.py`  
**Reference:** `gdnbench/reference.py:conv1d_prefill`  
**Official Tolerance:** `y`: `(rel_l2 <= 1.0e-2, max_rel <= 2.0e-2)`; `conv_state`: **exact (`0.0, 0.0`)**  
**Target GPU Validation Status (NVIDIA L4):** **PENDING (NOT EXECUTED ON L4)**

---

## 1. Architecture & Algorithm

- **Fast path (`K == 4`, `bf16`, 8-byte aligned `weight` and `conv_state`, CUDA contiguous):** single fused Triton kernel `_conv1d_prefill_k4_kernel` with grid `(cdiv(C, BLOCK_C), cdiv(T, CHUNK_T), B)`, `CHUNK_T = 32`, `BLOCK_C = 128` (`num_warps = 2` for `B*T <= 256`, else `4`).
  - Loads weights `[BLOCK_C, 4]` as `uint64` (`evict_last`), unpacks bf16 → fp32 via bit shifts.
  - Preloads 3-token causal halo (`t0-3..t0-1`, masked to 0 before `t=0`).
  - Slides 4-element register window `(x0, x1, x2, x3)` across `CHUNK_T` tokens, computing causal conv + SiLU in fp32.
  - Final chunk (`t0 + CHUNK_T >= T`) packs exact bf16 `[T-4..T-1]` (zero-padded where `T < K`) into a single coalesced `uint64` store.
- **Fallback path (`K != 4`, FP16/FP32, unaligned, non-contiguous, non-CUDA):** delegates to `reference.conv1d_prefill`.

---

## 2. Static Correctness Audit

| Check | Result | Notes |
|---|---|---|
| Little-endian bf16 bit-packing math | Verified statically | `w0..w3` shift/mask extraction and `s0 \| (s1<<16) \| (s2<<32) \| (s3<<48)` packing are exact for little-endian IEEE bf16. |
| **Triton 3.1.0 + PyTorch 2.5.1 `uint64`/`uint16` risk (CP1)** | **High risk — test first on L4** | Verified on PyTorch 2.7.1 + Triton 3.3.1 (RTX 3050); **unverified on Modal's PyTorch 2.5.1 + Triton 3.1.0**. Added `bf16_uint64_bitcast` smoke test to `scripts/l4_pipeline.py`. |
| CUDA / contiguity / `T > 0` guards | **Fixed (CP3)** | Added `B > 0`, `T > 0`, `C > 0`, `is_cuda`, `is_contiguous` to fast-path condition. |
| Short sequences (`T = 1, 2, 3 < K`) | Verified statically | Halo and state loads mask negative indices to `0`. |
| FP16 / FP32 support | Correct via fallback | Uses `reference.conv1d_prefill` (slow on GPU if non-bf16 is ever benchmarked). |
| Exact `conv_state` preservation | Verified statically | Raw `uint16` bit patterns copied with zero float conversion. |
| Gradients / backward pass | N/A | Inference-only forward slot. |
| L4 optimization notes | Pending GPU | Tail chunk re-loads `s0..s3` from `X_u16_ptr`; consider packing from loop registers + sweeping `CHUNK_T`, `BLOCK_C`, `num_warps`. |

---

## 3. Historical Reference Evidence (Non-L4 — RTX 3050 A Laptop GPU)

From `my_submission/score_conv1d_prefill_local.json` (earlier PyTorch 2.7.1+cu128 / Triton 3.3.1 run):

- `10/10` historical cases passed on RTX 3050.
- `conv_state`: `rel_l2 = 0.0`, `max_rel = 0.0` (exact) on every case.
- Worst `y` error: `rel_l2 = 1.38e-5`, `max_rel = 1.28e-3` (>15× below limits).

---

## 4. Target NVIDIA L4 Validation Results

- **Status:** `PENDING` (0/10 official cases executed on L4).
