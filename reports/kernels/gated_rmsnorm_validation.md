# Kernel Validation Report — `gated_rmsnorm`

**Source:** `my_submission/kernels/gated_rmsnorm.py`  
**Reference:** `gdnbench/reference.py:gated_rmsnorm`  
**Official Tolerance:** `y`: `(rel_l2 <= 1.0e-2, max_rel <= 2.0e-2)`  
**Target GPU Validation Status (NVIDIA L4):** **PENDING (NOT EXECUTED ON L4)**

---

## 1. Architecture & Algorithm

Single fused Triton kernel (`_gated_rmsnorm_kernel`):
- Grid: `(cdiv(N, BLOCK_R),)` with `BLOCK_D = triton.next_power_of_2(D)` and constexpr `ALL_D_VALID = (BLOCK_D == D)`.
- Dispatches `(BLOCK_R, num_warps)`: `(2, 1)` for `N <= 64`, `(16, 4)` for `N <= 8192`, `(16, 2)` for `N <= 131072`, `(1, 4)` for `N > 131072`.
- Loads `x`, `z` (`evict_first`) and `weight` (`evict_last`), computes `mean_sq = sum(x^2)/D`, `rstd = rsqrt(mean_sq + eps)`, `silu_z = z * sigmoid(z)`, multiplies in fp32, casts output to `x.dtype`.

---

## 2. Static Correctness Audit

| Check | Result | Notes |
|---|---|---|
| Mathematical equivalence | Verified statically | Exact match to `reference.py:gated_rmsnorm`. |
| Non-power-of-two `D` & partial row tiles | Verified statically | Uses `col_mask = cols < D` when `not ALL_D_VALID`, `other=0.0` so reduction excludes padding, divides by `D` (not `BLOCK_D`). |
| Empty / non-CUDA / non-contiguous guard | **Fixed (R3)** | Returns `torch.empty_like(x)` when `N == 0` or `D == 0`; falls back to `reference.gated_rmsnorm` for non-CUDA or non-contiguous tensors. |
| FP16 / BF16 / FP32 support | Needs GPU verification | All reductions and multiplications occur in fp32; output converts to `Y_ptr.dtype.element_ty`. |
| Memory safety / input immutability | Verified statically | Read-only inputs; allocates new `y`. |
| Gradients / backward pass | N/A | Inference-only forward slot. |
| L4 optimization notes | Pending GPU | `BLOCK_R=1, num_warps=4` for `N > 131072` assigns 1 bf16 element/thread (no 128-bit vector load); sweep `BLOCK_R ∈ {4, 8, 16}` post-correctness. |

---

## 3. Historical Reference Evidence (Non-L4 — RTX 3050 A Laptop GPU)

From `my_submission/score_gated_rmsnorm_local.json` (earlier PyTorch 2.7.1+cu128 / Triton 3.3.1 run):

- `16/16` historical cases passed on RTX 3050.
- Worst `y` error: `rel_l2 = 1.42e-5`, `max_rel = 1.08e-3` (>18× below limits).

---

## 4. Target NVIDIA L4 Validation Results

- **Status:** `PENDING` (0/16 official cases executed on L4).
