# Triton Kernel Profiling and Auto-Tuning

## Status

**GPU profiling and tuning: PENDING.** NVIDIA-SMI detects an RTX 3050 A Laptop GPU, but the current host has CPU-only PyTorch, no `nvcc`, no Triton installation, and no L4. The model checkpoint is complete and all 488 tensors were read on CPU. The generated JSON reports record the blockers; no latency, speedup, throughput, memory, or L4 result has been fabricated.

- Profiling report: [kernel_profile.json](reports/kernel_profile.json)
- Auto-tuning report: [kernel_autotune.json](reports/kernel_autotune.json)

## Implemented workflow

The profiling command covers `gdn_prefill`, `gdn_decode`, `gated_rmsnorm`, `conv1d_prefill`, and `conv1d_decode`. It uses the official `gdnbench.kernel_bench` reference functions, `CHECK_SHAPES`, `BENCH_SHAPES`, `TOLERANCES`, and correctness checks. The benchmark uses `time_shape` and the evaluator's interleaved CUDA-event timing, including its L2 flush and spin methodology.

For each correctly validated benchmark shape, the report records input/output shape and dtype, reference and custom median/minimum latency, speedup, throughput, peak allocated/reserved memory growth, repetition count, and a cold-first-call versus warmed-call compilation-overhead estimate. The compilation estimate is explicitly noted as host wall-time difference, not a pure compiler timer.

The tuning command applies temporary launch-parameter overrides around unchanged Triton wrapper calls. It sweeps deterministic, bounded candidates for applicable tile/block sizes, `num_warps`, and `num_stages`; recomputes affected launch grids; and validates each candidate against official check shapes, its target benchmark shape, and recorded real activations. A candidate is timed only if every correctness case passes. Recommendations are per-shape and are report-only: the submission kernels and evaluator interfaces are not modified.

## Local test status

`python -m unittest discover -s tests -v` ran **45 tests: 44 passed, 1 GPU-only test skipped**. CPU-compatible cases cover candidate enumeration, launch-grid adjustment, override forwarding, correctness-gated recommendations, pending JSON reports, report-directory creation, and error tracebacks. These tests exercise profiling infrastructure only; they are not CUDA kernel validation.

## Commands

Run from the repository root in an environment with the complete model weights, CUDA-enabled PyTorch, and a compatible Triton version:

```powershell
python scripts/l4_preflight.py
python scripts/profile_triton_kernels.py
python scripts/autotune_kernels.py
```

For shorter evaluator timing intervals:

```powershell
python scripts/profile_triton_kernels.py --quick
python scripts/autotune_kernels.py --quick
```

The default reports are written under `my_submission/reports/`. Override a report path with `--out <path>` or the submission directory with `--submission <path>`. The commands do not start Modal jobs.

## Remaining blockers

- Install/activate CUDA-enabled PyTorch and compatible Triton in the execution environment.
- Provide the complete model configuration and all referenced safetensors shards.
- Run on an authorized NVIDIA L4 to establish L4-specific results.
- Review correctness-passing candidate results before changing any production launch defaults.
