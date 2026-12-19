# L4 Kernel Validation

## Status

**GPU validation: PENDING.** No Modal GPU job was launched and no L4 performance numbers are claimed. Current machine preflight details are recorded in [l4_environment.json](reports/l4_environment.json); validation and benchmark results are written to [l4_kernel_validation.json](reports/l4_kernel_validation.json) and [l4_kernel_benchmark.json](reports/l4_kernel_benchmark.json).

## Current preflight

| Check | Observed result |
|---|---|
| Python | 3.13.1 |
| PyTorch | 2.7.0+cpu; CUDA build unavailable |
| CUDA / GPU | CUDA unavailable; no NVIDIA GPU detected |
| Triton | Not installed |
| safetensors / huggingface_hub | Installed |
| Model files | `config.json` exists in the local cache, but the referenced safetensors shard is missing |
| Kernel correctness | 0 cases run; pending CUDA/Triton/model prerequisites |
| Kernel performance | No measurements collected |

## Coverage and methodology

The scripts exercise `gated_rmsnorm`, `conv1d_prefill`, `conv1d_decode`, `gdn_prefill`, and `gdn_decode` using `gdnbench.reference` and the official evaluator's `CHECK_SHAPES`, `BENCH_SHAPES`, `TOLERANCES`, output contracts, and real model activations. Checks cover output structure, shape, dtype, finite values, non-state input immutability, and in-place state results.

Benchmarks use `gdnbench.kernel_bench.time_shape`, which warms both candidates and interleaves them using CUDA events. Cold first-call overhead is measured separately from warmed timing, and per-call peak allocated/reserved memory growth is recorded. The cold-minus-warmed value is an estimate, not a pure compiler-only timer.

## Commands

From the repository root:

```powershell
python scripts/l4_preflight.py
python scripts/validate_l4_kernels.py
python scripts/benchmark_l4_kernels.py
```

On Modal (only when explicitly authorized):

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode benchmark
```

Use `--quick` with the benchmark command for the evaluator's shorter timing duration. A complete benchmark is the preferred source for final performance results.
