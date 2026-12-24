# Kernel Validation Report — `conv1d_decode`

**Source:** `my_submission/kernels/conv1d_decode.py`  
**Reference:** `gdnbench/reference.py:conv1d_decode`  
**Official Tolerance:** `y`: `(rel_l2 <= 1.0e-2, max_rel <= 2.0e-2)`; updated `conv_state`: **exact (`0.0, 0.0`)**  
**Target GPU Validation Status (NVIDIA L4):** **PENDING (NOT EXECUTED ON L4)**

---

## 1. Architecture & Algorithm

- **Fast path (`K == 4`, `bf16`, 8-byte aligned `conv_state` and `weight`, CUDA contiguous):**
  - `B == 1`: `_conv1d_decode_k4_kernel` (`BLOCK_C=128`, `num_warps=1`).
  - `2 <= B <= 32`: `_conv1d_decode_k4_batch_kernel` (`BLOCK_C=256`, `BLOCK_B=1`, `num_warps=2`).
  - `B > 32`: `_conv1d_decode_k4_batch_kernel` (`BLOCK_C=64`, `BLOCK_B=4`, `num_warps=1`).
  - Treats `[4]` bf16 state and weight rows as coalesced `uint64` words; shifts in-place via `(s_u64 >> 16) | (x_u16 << 48)`; unpacks `[s1, s2, s3, x]` and weights to fp32 via bit shifts; computes causal dot product + SiLU in fp32.
- **Generic Triton path (`K != 4`, FP16/FP32, or unaligned):** `_conv1d_decode_generic_kernel` (`BLOCK_C=512`, `num_warps=4`).
- **Safety fallback:** delegates non-CUDA, non-contiguous, or empty inputs to `reference.conv1d_decode`.

---

## 2. Static Correctness Audit

| Check | Result | Notes |
|---|---|---|
| Packed shift/append & fp32 dot product | Verified statically | Exact bit-level left shift by 1 bf16 element and append of `x_u16`. |
| **Triton 3.1.0 + PyTorch 2.5.1 `uint64`/`uint16` risk (CD1)** | **High risk — test first on L4** | Verified on RTX 3050 (`torch 2.7.1 + triton 3.3.1`); **unverified on Modal (`torch 2.5.1 + triton 3.1.0`)**. Covered by added smoke test in `scripts/l4_pipeline.py`. |
| Mixed-dtype store in generic kernel | **Fixed (CD2)** | Changed `tl.store(s_base + K - 1, xv, ...)` to `xv.to(S_ptr.dtype.element_ty)` to match `reference.py` line 51. |
| CUDA / contiguity / positive-dim guards | **Fixed (CD3)** | Added wrapper fallback to `reference.conv1d_decode`. |
| `K == 1`, `K == 3`, `K == 5`, odd `C`, odd `B` | Verified statically | `tl.static_range(K - 1)` is empty for `K == 1`; `c_mask`/`b_mask` guard tails. |
| Gradients / backward pass | N/A | Inference-only forward slot. |
| L4 optimization notes (CD4) | Pending GPU | `B=1, C=6144, BLOCK_C=128` launches 48 blocks on L4's 58 SMs (10 SMs idle); sweep `BLOCK_C=64` (96 blocks) post-correctness. |

---

## 3. Historical Reference Evidence (Non-L4 — RTX 3050 A Laptop GPU)

From `my_submission/score_conv1d_decode_local.json` (earlier PyTorch 2.7.1+cu128 / Triton 3.3.1 run):

- `11/11` historical cases passed on RTX 3050.
- `conv_state`: `rel_l2 = 0.0`, `max_rel = 0.0` (exact) on every case.
- Worst `y` error: `rel_l2 = 5.23e-5`, `max_rel = 8.06e-4` (>24× below limits).

---

## 4. Target NVIDIA L4 Validation Results

- **Status:** `PENDING` (0/11 official cases executed on L4).
