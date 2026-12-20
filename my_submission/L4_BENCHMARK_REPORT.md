# NVIDIA L4 Benchmark Report

**Status: PENDING — no L4 timing or utilization measurements exist.**

## Required end-to-end scenarios

| Scenario | Reference latency | Custom latency | Speedup | Throughput | GPU utilization |
|---|---:|---:|---:|---:|---:|
| `prefill_b1_t4096` | Not measured | Not measured | Not measured | Not measured | Not measured |
| `prefill_b8_t512` | Not measured | Not measured | Not measured | Not measured | Not measured |
| `decode_b1_ctx512` | Not measured | Not measured | Not measured | Not measured | Not measured |
| `decode_b32_ctx256` | Not measured | Not measured | Not measured | Not measured | Not measured |

The local kernel-benchmark command was attempted:

```powershell
python scripts/benchmark_l4_kernels.py
```

It exited with code 2 at the readiness gate. The refreshed
[`reports/l4_kernel_benchmark.json`](reports/l4_kernel_benchmark.json) records
`PENDING`, zero kernels, and zero shapes. This is the per-kernel benchmark
runner; it is not evidence for the four end-to-end scenarios above.

The official `evaluate.py` timing path records paired reference/custom
latencies and speedups for those four scenarios in its score JSON, but it was
not executed on an L4. No `score_l4.json` was produced by this run. The current
score schema does not record GPU utilization; no utilization sampler ran.
Historical RTX 3050 measurements in `BENCHMARK_NOTES.md` are not L4 results
and are intentionally excluded.

## Configured remote environment (not executed)

`my_submission/modal_eval.py` specifies:

- Base image: `nvidia/cuda:12.8.0-devel-ubuntu22.04`
- Python: 3.12
- PyTorch: 2.5.1
- Triton: 3.1.0
- Modal GPU: L4
- Persistent model volume: `gdn-qwen35-08b-cache`

These are source configuration values only. Remote software versions, L4
availability, Triton compilation, and CUDA smoke behavior have not been
observed. The authorized preflight attempt built the image and installed the
pinned packages, but Modal rejected the L4 function before execution with
`Please add a payment method to use L4 GPU functions.` No GPU was allocated,
so no benchmark process ran.

## Reproduction after L4 authorization

First run preflight and kernel correctness; only benchmark a correctness-passing
submission:

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json
```

Use the full (non-quick) evaluator schedule for final results. Record the
actual score JSON and hardware utilization evidence; do not substitute
historical/local or estimated values.
