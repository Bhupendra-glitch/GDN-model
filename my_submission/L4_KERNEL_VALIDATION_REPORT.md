# L4 Kernel Validation

## Status

**GPU validation: PENDING.** No Modal GPU job was launched and no L4 performance numbers are claimed. Current machine preflight details are recorded in [l4_environment.json](reports/l4_environment.json); validation and benchmark results are written to [l4_kernel_validation.json](reports/l4_kernel_validation.json) and [l4_kernel_benchmark.json](reports/l4_kernel_benchmark.json).

## Current preflight

| Check | Observed result |
|---|---|
| Python | 3.13.1 |
| PyTorch | 2.7.0+cpu; CUDA build unavailable |
| Driver-visible GPU | NVIDIA GeForce RTX 3050 A Laptop GPU, 4094 MiB; driver 592.82; not an L4 |
| CUDA toolkit | `nvcc` not found; PyTorch CUDA runtime unavailable |
| Triton | Not installed |
| safetensors / huggingface_hub | Installed |
| Model files | Config and indexed shard present; all 488 tensors read successfully on CPU |
| Kernel correctness | 0 cases run; blocked on CUDA-enabled PyTorch and Triton |
| Kernel performance | No measurements collected |

## Implementation and local test status

The missing 1.75 GB checkpoint shard was downloaded and all 488 safetensors tensors were successfully read with CPU PyTorch. The latest preflight is `BLOCKED`; kernel validation and benchmarking are `PENDING`, with zero GPU cases and no measurements. `python -m unittest discover -s tests -v` ran **45 tests: 44 passed, 1 GPU-only test skipped**. These CPU/mock tests do not establish GPU validation.

Modal `preflight`, `validate`, and `benchmark` modes are wired to their respective scripts and save returned reports under `my_submission/reports/`. Non-zero script exit codes now propagate from the Modal entrypoint after the report is saved. The modes were verified by inspection; **no Modal job was launched**.

The custom `Backbone` reuses `SlotBackbone`'s prefill/decode API and cache reset/initialization. Its GDN path delegates convolution and SSM state updates to the submission slots; mixed full-attention layers continue through the reference model's attention/KV-cache path. CPU parity tests pass. Full CUDA E2E correctness is still unverified.

## Coverage and methodology

The scripts exercise `gated_rmsnorm`, `conv1d_prefill`, `conv1d_decode`, `gdn_prefill`, and `gdn_decode` using `gdnbench.reference` and the official evaluator's `CHECK_SHAPES`, `BENCH_SHAPES`, `TOLERANCES`, output contracts, and real model activations. Checks cover output structure, shape, dtype, finite values, non-state input immutability, and in-place state results.

Benchmarks use `gdnbench.kernel_bench.time_shape`, which warms both candidates and interleaves them using CUDA events. Cold first-call overhead is measured separately from warmed timing, and per-call peak allocated/reserved memory growth is recorded. The cold-minus-warmed value is an estimate, not a pure compiler-only timer.

## Commands

From the repository root:

```powershell
python scripts/l4_preflight.py
python scripts/validate_l4_kernels.py
python scripts/benchmark_l4_kernels.py
python evaluate.py my_submission --e2e-only --quick
```

The E2E command is prepared but must run in a compatible CUDA/Triton environment with the model weights available. On Modal (only after explicitly authorizing GPU jobs):

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode benchmark
modal run my_submission/modal_eval.py --mode e2e-validate
```

Use `--quick` with the benchmark command for the evaluator's shorter timing duration. A complete benchmark is the preferred source for final performance results.

The Modal image uses Python 3.12 on CUDA 12.8 and pins the known matched PyTorch 2.5.1 / Triton 3.1.0 pair. The pair is a reproducible build specification, not an L4 execution result; run `preflight` first and review its reported versions and GPU before validation. For a local Linux CUDA setup:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.5.1" "triton==3.1.0" safetensors huggingface_hub
hf download Qwen/Qwen3.5-0.8B --local-dir "$HOME/models/qwen35-0.8b"
export GDN_MODEL_PATH="$HOME/models/qwen35-0.8b"
python scripts/l4_preflight.py
```

Only continue when preflight says `READY` and identifies the intended GPU. This Windows host detects an RTX 3050 but has CPU-only PyTorch, no `nvcc`, and no Triton; it cannot validate the target L4.

For Modal, install the CLI with `python -m pip install modal`, authenticate using `modal setup`, then use the commands above only after authorizing a GPU job. Neither installation guidance nor the image specification means a Modal run has occurred.

## Remaining execution prerequisites

- An NVIDIA CUDA-enabled PyTorch runtime and compatible Triton installation.
- The complete Qwen3.5-0.8B model configuration and safetensors weights.
- An authorized NVIDIA L4 Modal run for target-GPU validation and performance measurements.
- Successful kernel correctness results before treating benchmark timings as valid; then execute the prepared E2E command.
