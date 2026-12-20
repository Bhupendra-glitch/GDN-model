# GPU Memory Baseline vs. Optimized

**Status: BLOCKED.** The baseline/optimized A/B command was executed, but
preflight prevented CUDA allocation, correctness checks, and measurement. The
JSON files intentionally contain `null` for all runtime memory, latency,
throughput, reduction, and OOM metrics.

| Workload | Baseline peak allocated/reserved | Optimized peak allocated/reserved | Reduction | Status |
|---|---|---|---|---|
| GDN prefill, B=1/8/64, T=512/4096 | Not measured | Not measured | Not calculable | BLOCKED |
| GDN decode, B=1/8/64, 32 steps | Not measured | Not measured | Not calculable | BLOCKED |
| Conv1D prefill/decode and RMSNorm | Not measured | Not measured | Not calculable | BLOCKED |
| Full backbone | Not measured | Not measured | Not calculable | BLOCKED |

Memory reduction remains undefined because no baseline or optimized GPU peak
was collected:

```text
((baseline_peak - optimized_peak) / baseline_peak) * 100
```

An instantaneous `nvidia-smi` reading of the local RTX 3050 is not a workload
measurement. Existing GDN prefill tensor-lifetime figures in
`gpu_memory_analysis.json` are static estimates only and are excluded from this
comparison. Do not interpret them as `torch.cuda.max_memory_allocated` or
`torch.cuda.max_memory_reserved`.

The attempted A/B run is recorded in
[`gpu_memory_lifetime_execution.log`](gpu_memory_lifetime_execution.log); its
machine-readable result is
[`gdn_prefill_memory_lifetime.json`](gdn_prefill_memory_lifetime.json).
Separate pending records are
[`gpu_memory_baseline.json`](gpu_memory_baseline.json) and
[`gpu_memory_optimized.json`](gpu_memory_optimized.json).

## Blockers and next actions

The host exposes an RTX 3050 Laptop GPU (4 GiB), not an L4; system PyTorch is
CPU-only, Triton is missing, and `nvcc` is unavailable. Use an authorized CUDA
Linux environment with an NVIDIA L4, then run the correctness-gated
`benchmark_gdn_memory_lifetime.py` A/B and per-component/full-backbone matrix.
Record warm-up and steady-state peaks separately. Only compare reductions for
matching shapes, dtypes, live inputs, and allocator conditions.
