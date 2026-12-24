# Kernel Validation Report — `gdn_decode`

**Source:** `my_submission/kernels/gdn_decode.py`  
**Reference:** `gdnbench/reference.py:gdn_decode`  
**Official Tolerance:** `o`: `(rel_l2 <= 1.0e-2, max_rel <= 2.0e-2)`; `state` (fp32, in place): `(rel_l2 <= 1.0e-3, max_rel <= 2.0e-3)`  
**Target GPU Validation Status (NVIDIA L4):** **PENDING (NOT EXECUTED ON L4)**

---

## 1. Architecture & Algorithm

Single fused Triton kernel (`_gdn_decode_kernel`):
- Grid: `(B * H, cdiv(D, BLOCK_V))` with `BLOCK_V = 32` (`num_warps = 4` for `B <= 64`, `num_warps = 2` for `B > 64`).
- Exploits column independence along value dimension `v` of `S[D, D]`.
- Loads `q_raw`, `k_raw` (`evict_last`), `v_val`, gates (`a`, `b`, `A_log`, `dt_bias`), and state tile `S[:, v_offs]` (`evict_first`) once in fp32.
- Performs L2-norm + `1/sqrt(D)` scaling, overflow-safe `softplus`, state decay, delta-rule update, in-place fp32 state store, and readout from updated `S`, casting `o` to `qkv.dtype`.

---

## 2. Static Correctness Audit

| Check | Result | Notes |
|---|---|---|
| Mathematical equivalence | Verified statically | Order matches `reference.py:gdn_decode`: decay → `kv = S^T k` → `delta = beta*(v - kv)` → `S += k delta^T` → `o = S^T q`. |
| Shapes, strides, layout | Verified statically | `o [B, H, D] qkv.dtype`, `state [B, H, D, D] fp32` updated in place. |
| Non-power-of-two `D` / guard | **Fixed (D1)** | Added fallback to `reference.gdn_decode` when `D` is non-Po2, `<= 0`, `B <= 0`, non-CUDA, or non-contiguous. `v_offs` already masked for `D < BLOCK_V`. |
| FP16 / BF16 / FP32 support | Needs GPU verification | Internal math is pure fp32; `qkv` and `o` convert via `.to(tl.float32)` / `.to(O_ptr.dtype.element_ty)`. |
| Masking & boundary conditions | Verified statically | `v_mask = v_offs < D` guards `v`, `S` load/store, and `O` store. |
| In-place state safety | Verified statically | Disjoint `pid_v` tiles write non-overlapping columns of `S`. |
| Gradients / backward pass | N/A | Inference-only forward slot. |
| L4 optimization notes | Pending GPU | `B=1` launches 64 blocks on 58 SMs; sweep `BLOCK_V ∈ {8, 16, 32, 64}` and cache eviction policies post-correctness. |

---

## 3. Historical Reference Evidence (Non-L4 — RTX 3050 A Laptop GPU)

From `my_submission/score_gdn_decode_local.json` (earlier PyTorch 2.7.1+cu128 / Triton 3.3.1 run):

- `11/11` historical cases passed on RTX 3050.
- Worst `state` error: `rel_l2 = 7.33e-8`, `max_rel = 1.57e-7` (>10,000× below limits).
- Worst `o` error: `rel_l2 = 2.58e-5`, `max_rel = 7.35e-4` (>27× below limits).

---

## 4. Target NVIDIA L4 Validation Results

- **Status:** `PENDING` (0/11 official cases + 256-step drift test pending on L4).
