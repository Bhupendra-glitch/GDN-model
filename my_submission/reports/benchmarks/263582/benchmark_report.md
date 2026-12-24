# Benchmark run 263582

- **Status:** `BLOCKED`
- **Generated (UTC):** 2026-12-24T20:51:35.740573Z
- **Hardware:** NVIDIA GeForce RTX 3050 A Laptop GPU
- **Git:** `2dec5dc44e01adb157d9493f95e2f6395a6d8cdd` (main)
- **Data origin:** `not_measured`

| Suite | Status | Passed | Failed | Pending | Skipped |
|---|---:|---:|---:|---:|---:|
| e2e | BLOCKED | 0 | 0 | 4 | 0 |
| kernel | BLOCKED | 0 | 0 | 16 | 0 |
| memory | BLOCKED | 0 | 0 | 3 | 0 |

## Blockers

- CUDA is unavailable; an NVIDIA CUDA-enabled PyTorch runtime is required.
- Triton is not installed; custom kernel imports and execution require Triton.

## Case outcomes

### kernel

- `gdn_prefill:1x4096` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_prefill:4x2048` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_prefill:1x16384` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_decode:1` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_decode:32` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_decode:256` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gated_rmsnorm:16` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gated_rmsnorm:4096` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gated_rmsnorm:65536` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gated_rmsnorm:262144` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `conv1d_prefill:1x4096` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `conv1d_prefill:4x2048` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `conv1d_prefill:1x16384` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `conv1d_decode:1` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `conv1d_decode:32` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `conv1d_decode:256` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending

### e2e

- `e2e:prefill_b1_t4096` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `e2e:prefill_b8_t512` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `e2e:decode_b1_ctx512` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `e2e:decode_b32_ctx256` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending

### memory

- `gdn_prefill_memory_lifetime:1x4096` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_prefill_memory_lifetime:4x2048` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending
- `gdn_prefill_memory_lifetime:1x16384` - **PENDING** (baseline status=PENDING, optimized status=PENDING); baseline=pending ms, optimized=pending ms, speedup=pending

## Evidence notes

Missing measurements are `null`; they are not zero. Static memory estimates are not VRAM measurements. Cross-run comparisons require matching hardware/software metadata, identical case configuration, and correctness-passing measurements.
