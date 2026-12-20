# Benchmark & Optimization Notes

## Hardware & Environments
- **Local Dev GPU**: NVIDIA GeForce RTX 3050 A Laptop GPU (4 GB VRAM), PyTorch 2.7.1+cu128, Triton 3.3.1
- **Target Scoring GPU**: NVIDIA L4 (24 GB VRAM) via Modal (`my_submission/modal_eval.py`)

The local numbers below are previously recorded RTX 3050 results and were not re-run in this validation pass. The current host sees the RTX 3050 through NVIDIA-SMI, but its active PyTorch is `2.7.0+cpu` and Triton is unavailable; these historical measurements are not L4 results.

---

## Phase 1: Baseline Metrics

### Local Kernel Baseline (`evaluate.py --baseline --kernels-only --quick`)
| Kernel | Shape | Baseline (ms) | Correctness |
| :--- | :--- | ---: | :--- |
| `conv1d_prefill` | `1x4096` | 24.3845 | 10/10 PASS |
| `conv1d_prefill` | `4x2048` | 48.7138 | |
| `conv1d_prefill` | `1x16384` | 97.4705 | |
| `conv1d_decode` | `1` | 0.0287 | 11/11 PASS |
| `conv1d_decode` | `32` | 0.1505 | |
| `conv1d_decode` | `256` | 1.7879 | |
| `gdn_prefill` | `1x4096` | 28.2353 | 10/10 PASS |
| `gdn_prefill` | `4x2048` | 53.9884 | |
| `gdn_prefill` | `1x16384` | 616.2023 | |
| `gdn_decode` | `1` | 0.1772 | 11/11 PASS |
| `gdn_decode` | `32` | 2.8969 | |
| `gdn_decode` | `256` | 23.2540 | |
| `gated_rmsnorm` | `16` | 0.0686 | 16/16 PASS |
| `gated_rmsnorm` | `4096` | 0.1362 | |
| `gated_rmsnorm` | `65536` | 4.7739 | |
| `gated_rmsnorm` | `262144` | 19.0833 | |

### Local Slot Profiling Baseline (`profile_slots.py`)
| Scenario | Total (ms) | No-Slots (ms) | Slot Share | Ceiling | Slot Costs (ms) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `prefill_b1_t4096` | 1914.740 | 838.597 | 56.2% | 2.28x | conv1d_prefill 441.749, gdn_prefill 546.131, gated_rmsnorm 90.428 |
| `prefill_b8_t512` | 1515.301 | 476.480 | 68.6% | 3.18x | conv1d_prefill 432.534, gdn_prefill 513.730, gated_rmsnorm 83.423 |
| `decode_b1_ctx512` | 36.774 | 18.891 | 48.6% | 1.95x | conv1d_decode 3.641, gdn_decode 11.024, gated_rmsnorm 2.874 |
| `decode_b32_ctx256` | 102.290 | 45.957 | 55.1% | 2.23x | conv1d_decode 3.296, gdn_decode 52.317, gated_rmsnorm 1.248 |

### Local E2E Baseline (`evaluate.py --baseline --e2e-only --quick`)
- Correctness: `top-1 agreement 1.0000` (1712 positions, 0 mismatches), `KL mean 0.00e+00` -> PASS
- `prefill_b1_t4096`: 1913.26 ms
- `prefill_b8_t512`: 1524.17 ms
- `decode_b1_ctx512`: 39.99 ms/step
- `decode_b32_ctx256`: 102.78 ms/step (note: second candidate hit 4 GB VRAM paging)

---

## Phase 2: Kernel Optimization Log

### 1. `gated_rmsnorm` (Fused Triton Kernel)
- **File**: `my_submission/kernels/gated_rmsnorm.py`
- **Changes**: Single fused kernel loading `x`, `z` (`evict_first`) and `weight` (`evict_last`) once, computing `mean(x^2)` reduction, `rsqrt`, `silu(z)`, and scaling in fp32, casting output to bf16. Dispatched `(BLOCK_R, num_warps)` by row count `N` (`(2,1)` for `N<=64`, `(16,4)` for `N<=8192`, `(16,2)` for `N<=131072`, `(1,4)` for `N>131072`).
- **Local RTX 3050 Results** (`16/16` correctness PASS, max `rel_l2 = 1.45e-5`, max `max_rel = 1.08e-3`):
  - `N=16`: `0.0686 ms -> 0.0041 ms` (`16.75x`)
  - `N=4096`: `0.1372 ms -> 0.0317 ms` (`4.32x`)
  - `N=65536`: `4.7698 ms -> 0.4403 ms` (`10.83x`)
  - `N=262144`: `19.0853 ms -> 1.6988 ms` (`11.23x`)
  - **Geomean**: `9.69x`

### 2. `conv1d_decode` (Fused Triton Kernel with `uint64` State Bit-Packing)
- **File**: `my_submission/kernels/conv1d_decode.py`
- **Changes**: Treated `[B, C, 4]` `conv_state` and `[C, 4]` `weight` as `uint64` per channel so loads/stores are 100% coalesced across `C`. Updated `conv_state` in place via `(s_u64 >> 16) | (x_u16 << 48)` (bitwise identical to shift+append), unpacked `bf16 -> fp32` in registers via bit shifts, computed causal conv + SiLU in fp32. Tuned `(BLOCK_C, BLOCK_B, num_warps)` per batch regime.
- **Local RTX 3050 Results** (`11/11` correctness PASS, `conv_state` exact `0.0`, max `y` `rel_l2 = 5.23e-5`):
  - `B=1`: `0.0287 ms -> 0.0061 ms` (`4.67x`)
  - `B=32`: `0.1495 ms -> 0.0379 ms` (`3.95x`)
  - `B=256`: `1.7879 ms -> 0.2796 ms` (`6.40x`)
  - **Geomean**: `4.90x`

### 3. `conv1d_prefill` (Fused Triton Kernel with Register Sliding Window)
- **File**: `my_submission/kernels/conv1d_prefill.py`
- **Changes**: Fused causal conv1d + SiLU + `conv_state` extraction over `[CHUNK_T=32, BLOCK_C=128]` tiles (`num_warps=4`) using a 4-element sliding register window along `T`. Eliminated fp32 padded intermediates; tail chunk writes exact bf16 `conv_state` via coalesced `uint64` store.
- **Local RTX 3050 Results** (`10/10` correctness PASS, `conv_state` exact `0.0`, max `y` `rel_l2 = 1.38e-5`):
  - `1x4096`: `24.3696 ms -> 0.8842 ms` (`27.56x`)
  - `4x2048`: `48.6839 ms -> 1.7316 ms` (`28.12x`)
  - `1x16384`: `97.5288 ms -> 3.4222 ms` (`28.50x`)
  - **Geomean**: `28.06x`

### 4. `gdn_decode` (Fused Column-Tiled Triton Kernel)
- **File**: `my_submission/kernels/gdn_decode.py`
- **Changes**: Fused `prepare()` (`l2norm`, `exp(A_log) * softplus`, `sigmoid`) + state decay + delta-rule update + readout in pure fp32, tiling `S[128, 128]` across `BLOCK_V=32` columns (`num_warps=4` for `B<=64`, `num_warps=2` for `B>64`) so `S` is read/written from DRAM once instead of 7 times.
- **Local RTX 3050 Results** (`11/11` correctness PASS, `state` max `rel_l2 = 7.35e-8`, `max_rel = 2.09e-7`; `o` max `rel_l2 = 4.93e-5`, `max_rel = 1.47e-3`):
  - `B=1`: `0.2058 ms -> 0.0195 ms` (`10.58x`)
  - `B=32`: `2.8877 ms -> 0.5898 ms` (`4.90x`)
  - `B=256`: `23.2961 ms -> 4.7852 ms` (`4.87x`)
  - **Geomean**: `6.32x`
