# GDN Prefill Scratch-Lifetime Optimization

## Status

The optimized entry point now drops Python references to intermediates after their final kernel consumer. The six Triton launches, arithmetic, public `gdn_prefill` signature, and returned output/state are unchanged. CUDA correctness and allocator measurements are **PENDING**.

The machine-readable A/B report is [gdn_prefill_memory_lifetime.json](reports/gdn_prefill_memory_lifetime.json). The static tensor-lifetime estimate is included in [gpu_memory_analysis.json](reports/gpu_memory_analysis.json); static byte estimates are not measured VRAM.

## Lifetime map

| Intermediate | Last consumer | Optimized release point |
|---|---|---|
| `A_buf` | triangular solve | Immediately after `_solve_tril_64x64_kernel` launch |
| `Tinv_buf`, `v_buf`, `beta_buf` | U/W computation | Immediately after `_chunk_uw_kernel` launch |
| `u_buf`, `w_buf` | forward-H | Immediately after `_chunk_fwd_h_kernel` launch |
| `q_buf`, `k_buf`, `gc_buf`, `h_buf`, `vn_buf` | forward-O | Immediately after `_chunk_fwd_o_kernel` launch |
| `o`, `state` | returned to caller | Retained |

These are ordinary Python reference deletions, not manual storage reuse. Operations use the current CUDA stream as before; no synchronization or custom allocator was added. The baseline entry point, `gdn_prefill_baseline`, calls the same implementation with release behavior disabled for A/B testing.

## Static estimate (not a GPU result)

Using the local model dimensions (`H=16`, `D=128`) and bf16 benchmark shapes, the phase-based model estimates:

| Batch x sequence | Baseline estimated peak live tensors | Optimized estimated peak live tensors | Estimated reduction |
|---|---:|---:|---:|
| 1 x 4096 | 177,733,632 bytes | 118,751,232 bytes | 58,982,400 bytes (33.19%) |
| 4 x 2048 | 357,564,416 bytes | 239,599,616 bytes | 117,964,800 bytes (32.99%) |
| 1 x 16384 | 707,788,800 bytes | 471,859,200 bytes | 235,929,600 bytes (33.33%) |

This estimate sums explicitly allocated tensors according to assumed live phases. It excludes inputs, allocator fragmentation, compiler/workspace allocations, and other model memory. It does not show actual peak allocated/reserved memory, allocator reuse, or memory traffic. No GPU memory reduction or latency benefit is claimed until A/B measurements run.

## Validation and blockers

The benchmark runs official `gdn_prefill` reference checks on evaluator check and benchmark shapes, compares baseline and optimized outputs/states, then measures warmed peak allocated/reserved bytes and interleaved CUDA-event latency. Failed correctness gates prevent measurement.

On this host, NVIDIA-SMI detects an RTX 3050 A Laptop GPU, but PyTorch is CPU-only, `nvcc` and Triton are unavailable, and no L4 is present. The missing checkpoint shard is downloaded and all 488 tensors were read on CPU. Accordingly the A/B report is `PENDING` with no GPU measurements. GPU tests are skipped in this environment.

The latest `python -m unittest discover -s tests -v` run executed **45 tests: 44 passed, 1 GPU-only test skipped**. `git diff --check` passed. The CPU lifetime tests verify source-level release ordering and pending-report generation; they do not prove CUDA allocator reuse or numerical equivalence.

Run local CPU-compatible tests:

```powershell
python -m unittest discover -s tests -v
git diff --check
```

On a CUDA/Triton environment with the required model weights, run the focused lifetime A/B measurement:

```powershell
python scripts/benchmark_gdn_memory_lifetime.py
```

The report covers the official GDN prefill benchmark shapes, including batch 1 x sequence 4096, batch 4 x sequence 2048, and batch 1 x sequence 16384. Do not interpret the static estimates as a substitute for this run.
