# Kernel Validation Report — `gdn_prefill`

**Source:** `my_submission/kernels/gdn_prefill.py`  
**Reference:** `gdnbench/reference.py:gdn_prefill`  
**Official Tolerance:** `o`: `(rel_l2 <= 1.5e-2, max_rel <= 3.0e-2)`; `state` (fp32): `(rel_l2 <= 1.5e-2, max_rel <= 2.5e-2)`  
**Target GPU Validation Status (NVIDIA L4):** **PENDING (NOT EXECUTED ON L4)**

---

## 1. Architecture & Algorithm

Six Triton kernel launches over chunk size `CHUNK = 64`:

1. `_gdn_prefill_prep_kernel`: fused Q/K L2 normalization, Q scaling by `1/sqrt(D)`, overflow-safe `g = -exp(A_log) * softplus(a + dt_bias)`, chunk-inclusive `gc = cumsum(g)`, `beta = sigmoid(b)`, and transpose `[B, T, C] -> [B, H, T_pad, D]`. Padded rows explicitly zero-filled for `q_hat`, `k_hat`, `v`, `g`, `beta`.
2. `_chunk_kkt_kernel`: computes strictly lower-triangular `A[r, c] = (k_r · k_c) * beta_r * exp(gc_r - gc_c)` in fp32 (`allow_tf32=False`).
3. `_solve_tril_64x64_kernel`: exact 4×16×16 block inversion of `(I + A)` via `_inv_16x16` forward substitution + Schur-complement block matmuls (`allow_tf32=False`), stored to `Tinv_buf` in `qkv.dtype`.
4. `_chunk_uw_kernel`: computes `u = T_inv @ (v * beta)` and `w = T_inv @ (k * beta * exp(gc))`.
5. `_chunk_fwd_h_kernel`: sequential recurrence across `n_chunks`, holding `S[D, BLOCK_V]` in fp32 registers (`BLOCK_V=32`), emitting `h_states` (`bf16`/`dt`), `vn` (`bf16`/`dt`), and final `S` (`fp32`).
6. `_chunk_fwd_o_kernel`: parallel over chunks, emitting `o = (q * exp(gc)) @ h + ((q @ k^T) * decay) @ vn` directly in `[B, T, H, D]` layout.

Two entry points exist: `gdn_prefill_baseline` (retains scratch references until return) and `gdn_prefill` (deletes consumed scratch references on the same CUDA stream immediately after their final consumer).

---

## 2. Static Correctness Audit

| Check | Result | Notes |
|---|---|---|
| Mathematical equivalence to `delta_rule_chunked` | Verified statically | `_inv_16x16` and 4×4 block lower-triangular inverse algebra checked term-by-term; decay diffs always `<= 0` (no `exp` overflow). |
| Shapes, strides, layout | Verified statically | Outputs `o [B, T, H, D] qkv.dtype`, `state [B, H, D, D] fp32`. |
| Non-power-of-two `D` / `D % 32 != 0` / `T == 0` | **Fixed (fallback guard)** | Added guard to fall back to `reference.gdn_prefill` when `D < 32`, `D % 32 != 0`, non-Po2 `D`, `B <= 0`, `T <= 0`, non-CUDA, or non-contiguous. |
| FP32 precision (`allow_tf32`) | **Fixed (G1)** | Added `allow_tf32=False` to all 7 previously unguarded `tl.dot` calls in `_chunk_uw_kernel`, `_chunk_fwd_h_kernel`, and `_chunk_fwd_o_kernel`. |
| Partial final chunk (`T % 64 != 0`) | Verified statically | Padded `q_hat`, `k_hat`, `v_raw`, `g_val`, `beta_val` are zeroed; `I+A` becomes block-diagonal with identity on padded rows; output store masks `t_offs < T`. |
| FP16 / BF16 / FP32 support | Needs GPU verification | FP16 intermediates (`Tinv`, `u`, `w`, `h`, `vn`) carry overflow risk on extreme magnitudes (max 65504); automated test added in `tests/test_kernel_contracts_gpu.py`. |
| Memory safety / input immutability | Verified statically | Inputs are read-only; no global state or host sync calls. |
| Recurrent state dependencies | Verified statically | Sequential chunk loop inside `_chunk_fwd_h_kernel`; `S` kept in fp32 registers and written out in fp32. |
| Gradients / backward pass | N/A | Inference-only forward slot per `GDN_Kernel_Challenge.pdf`. |
| `int32` offset risk | Documented (low) | `B=64, T=4096, C=6144` → `1.61B < 2.147B` elements; safe inside challenge limits. |

---

## 3. Historical Reference Evidence (Non-L4 — RTX 3050 A Laptop GPU)

From `my_submission/score_gdn_prefill_local.json` (earlier PyTorch 2.7.1+cu128 / Triton 3.3.1 run, prior to G1/G2 fixes):

| Case | `o` `rel_l2` / `max_rel` | `state` `rel_l2` / `max_rel` | Tolerance Status |
|---|---|---|---|
| `1x1` | `3.64e-3` / `4.18e-3` | `2.41e-3` / `3.97e-3` | Historical PASS |
| `2x37` | `3.58e-3` / `5.35e-3` | `3.41e-3` / `5.13e-3` | Historical PASS |
| `1x64` | `3.99e-3` / `5.32e-3` | `3.68e-3` / `5.70e-3` | Historical PASS |
| `3x1000` | `4.58e-3` / `7.41e-3` | `4.37e-3` / `5.04e-3` | Historical PASS |
| `1x4096` | `4.79e-3` / `7.87e-3` | `4.51e-3` / `3.95e-3` | Historical PASS |
| `4x2048` | `4.68e-3` / `7.46e-3` | `4.42e-3` / `5.65e-3` | Historical PASS |
| `1x16384` | `4.58e-3` / `7.19e-3` | `4.35e-3` / `7.42e-3` | Historical PASS |
| `real #0` | `2.26e-3` / `5.95e-3` | `2.41e-3` / `2.33e-3` | Historical PASS |
| `real #1` | `3.17e-3` / `1.05e-2` | `2.22e-3` / `3.10e-3` | Historical PASS |
| `real #2` | `3.99e-3` / `1.32e-2` | `2.60e-3` / `1.48e-3` | Historical PASS (2.27× margin on `max_rel`) |

---

## 4. Target NVIDIA L4 Validation Results

- **Status:** `PENDING` (0/10 official cases executed on L4).
- **Commands pending on authorized L4:** `python scripts/validate_l4_kernels.py`, `python -B -m unittest tests/test_kernel_contracts_gpu.py -v`, `python scripts/benchmark_gdn_memory_lifetime.py`.
