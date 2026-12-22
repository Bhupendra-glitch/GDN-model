# GPU Memory Optimization Report

## Status

**GPU measurements and optimization experiments: PENDING.** NVIDIA-SMI detects an RTX 3050 A Laptop GPU, but this machine has CPU-only PyTorch, no `nvcc`, no Triton installation, and no L4. The model checkpoint is now complete and all 488 tensors were read on CPU. No L4 jobs were launched. The static byte estimates below come from the local `config.json` dimensions and source-level tensor shapes; they are not observed peak VRAM or memory-traffic measurements.

Machine-readable analysis: [gpu_memory_analysis.json](reports/gpu_memory_analysis.json). The report-only GDN candidate experiment status is in [gdn_memory_optimization.json](reports/gdn_memory_optimization.json).

## Findings

### GDN prefill — largest static scratch footprint

The current prefill wrapper makes six launches: prep, KKT, triangular solve, UW, forward-H, and forward-O. It allocates padded Q/K/V/U/W/VN buffers, fp32 gate buffers, per-chunk A and inverse matrices, H states, final SSM state, and output. These tensor references coexist until the function returns, including scratch whose final consumer has already run.

The model configuration is available locally (`H=16`, `D=128`). For the official bf16 prefill benchmark shapes, the analyzer reports:

| Shape (B x T) | Explicit scratch bytes | Returned state + output bytes | All live tensor bytes before return |
|---|---:|---:|---:|
| 1 x 4096 | 159,907,840 | 17,825,792 | 177,733,632 |
| 4 x 2048 | 319,815,680 | 37,748,736 | 357,564,416 |
| 1 x 16384 | 639,631,360 | 68,157,440 | 707,788,800 |

These are sums of tensor sizes, excluding input tensors, allocator fragmentation, compiler/workspace allocations, and any extra model/backbone memory. They do **not** represent measured peak VRAM or global-memory traffic.

### Other kernels and integration

- **GDN decode:** in-place fp32 state, one launch, and distinct value-column tiles. Q/K and gate values are repeated across value tiles; whether a wider tile helps depends on L4 occupancy/register pressure.
- **Convolution prefill/decode:** K=4 paths reuse a short time window / packed state and return or update state without a full state copy. Candidate tiling needs device measurement.
- **Gated RMSNorm:** fused reduction/elementwise pass and one output allocation. Row tile and warp settings remain candidate tuning variables.
- **Backbone data movement:** several `.contiguous()` calls follow operations that normally produce contiguous layouts; actual copy behavior and end-to-end benefit are not measured here. Reference attention/KV-cache behavior is unchanged.

## Experiments and changes

No production kernel arithmetic, launch defaults, or public interfaces were changed. The new optimizer script can correctness-gate and benchmark existing GDN `BLOCK_V`/warp candidates using official checks and timing helpers.

The first experiment below is implemented with a retained baseline, but remains **unvalidated and unmeasured on a GPU**. The others are documented candidates:

1. Release consumed GDN prefill scratch after final same-stream consumers. `gdn_prefill_baseline` retains old lifetimes; `scripts/benchmark_gdn_memory_lifetime.py` gates A/B correctness and collects warmed peak allocated/reserved memory plus latency. The report remains PENDING until CUDA/Triton/model prerequisites are available.
2. Fuse chunk-local prep with KKT to reduce a launch and intermediate reads; first measure register/shared-memory pressure and occupancy.
3. Sweep forward-H/forward-O and decode value tiles with correctness gating.

There are no before/after timings, throughput results, peak-GPU-memory measurements, end-to-end latencies, or speedups to report.

## CPU-compatible tests

The added tests check allocation formulas, chunk-tail padding, dtype scaling, invalid arguments, report generation, and correctness-gated candidate selection. They do not execute Triton.

Run:

```powershell
python -m unittest discover -s tests -v
git diff --check
```

## Commands for the next stage

Generate a static estimate for a specific shape without a GPU:

```powershell
python scripts/analyze_gpu_memory.py --batch 1 --sequence 16384 --heads 16 --head-dim 128 --dtype bf16
```

On a compatible CUDA/Triton environment with complete model weights, first validate, then run memory analysis and GDN candidate sweeps:

```powershell
python scripts/validate_l4_kernels.py
python scripts/analyze_gpu_memory.py --quick
python scripts/optimize_gdn_memory.py --quick
python scripts/profile_triton_kernels.py --quick
python evaluate.py my_submission --e2e-only --quick
```

Use the full (non-`--quick`) timing schedule for final comparisons. No Modal jobs are started by these commands.

## Latest verification attempt (2026-12-22)

The local preflight confirms the checkpoint is present, but this Windows host
has an RTX 3050 Laptop GPU (4094 MiB), Python 3.13.1, and CPU-only PyTorch
2.7.0; CUDA, Triton, and `nvcc` are unavailable. The requested prefill A/B
runner consequently returned `PENDING`: no correctness cases or GPU
measurements ran. The Modal L4 preflight was also attempted and rejected
before the function started because Modal requires a payment method for L4
GPU functions. The full local pytest suite passed (51 passed, 1 GPU-only test
skipped).

No production kernel code was changed in this attempt. Baseline/optimized
peak VRAM, memory reduction, GPU numerical correctness, and latency remain
**unmeasured**. Existing measurements were not overwritten; latest
environment and attempt details are recorded additively in the baseline and
optimized JSON reports and in `reports/gpu_memory_comparison.md`.
