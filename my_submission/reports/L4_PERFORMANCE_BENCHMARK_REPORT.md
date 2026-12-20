# GDN-Model L4 Performance Benchmark Report

**Status: BLOCKED — no NVIDIA L4 execution or performance measurements were possible.**
This report records the current preflight and attempted commands. No CPU timing,
static estimate, or non-L4 GPU result is presented as an L4 measurement.

## 1. Environment

| Property | Observed value |
|---|---|
| Host OS / Python | Windows 11 / CPython 3.13.1 |
| Driver-visible GPU | NVIDIA GeForce RTX 3050 A Laptop GPU |
| Compute capability | 8.9 (driver-visible RTX 3050, not an L4) |
| VRAM | 4094 MiB |
| NVIDIA driver | 592.82 |
| `nvidia-smi` CUDA compatibility display | 13.1 (driver capability, not an installed toolkit) |
| CUDA toolkit / `nvcc` | Not found |
| System-Python PyTorch | 2.7.0+cpu; `torch.cuda.is_available()` is false; no CUDA build |
| Triton | Not installed |
| Model checkpoint | Complete config and indexed safetensors shard detected in the system-Python environment |
| Project `gdn-env` | Python 3.13.1, but PyTorch, Triton, safetensors, and huggingface_hub are not installed |
| L4 match | No |

The actual GPU memory at a single `nvidia-smi` snapshot was 0 MiB used of
4094 MiB. This is **not** a peak-memory measurement for any kernel or model.
No L4 compute capability, memory availability, or L4 software environment was
detected.

## 2. Audit and methodology

The audit covered `CODEBASE.md`, the five submission kernel modules, the
submission entry point, evaluator settings/reference timing, all five requested
scripts, and existing L4, profiling, correctness, and JSON reports. The
repository already provides official reference kernels, shape/tolerance sets,
interleaved CUDA-event timing, peak per-call allocation tracking, a custom
backbone validator, profiling, and correctness-gated launch tuning.

The existing per-kernel timing procedure warms each candidate with two calls,
estimates call duration with three calls, then measures an adaptive number of
interleaved repetitions (10 minimum, up to 600; 1.5 s target per candidate in
full mode). It flushes L2, uses a GPU spin to hide host launch overhead, and
checks outputs during timed repetitions. The timing summary now also retains
mean, median, nearest-rank p95, min, max, and repetitions, plus workload
throughput in the L4 benchmark report. The E2E timing result now records token
throughput and allocated/reserved peak memory for each backbone and scenario.
These reporting changes have unit tests; they are not performance results.

The current submission defines `Backbone` in `my_submission/solution.py` and
constructs `CustomGDNModel`. The E2E validation runner selects this
`submission.Backbone` when present; however, it never got past preflight, so
the custom backbone was **not executed**.

## 3. Per-kernel benchmark results

**No kernel was compiled, correctness-tested, or timed.** All latencies,
throughputs, peak allocation figures, and correctness metrics are unavailable.
Warm-up and measured iteration counts are consequently not applicable.

| Kernel | Official benchmark inputs | Status | Mean / median / p95 / min / max | Throughput | Peak GPU memory | Reference correctness |
|---|---|---|---|---|---|---|
| `gdn_prefill` | B1×T4096, B4×T2048, B1×T16384 | NOT RUN | Not measured | Not measured | Not measured | Not run |
| `gdn_decode` | B=1, 32, 256 | NOT RUN | Not measured | Not measured | Not measured | Not run |
| `gated_rmsnorm` | rows=16, 4096, 65536, 262144 | NOT RUN | Not measured | Not measured | Not measured | Not run |
| `conv1d_prefill` | B1×T4096, B4×T2048, B1×T16384 | NOT RUN | Not measured | Not measured | Not measured | Not run |
| `conv1d_decode` | B=1, 32, 256 | NOT RUN | Not measured | Not measured | Not measured | Not run |

Official correctness-only edge cases and recorded real activations were also
not executed. Exact shape lists and null measurement fields are in
[`l4_performance_benchmark.json`](l4_performance_benchmark.json).

## 4. End-to-end results

The official evaluator config (`gdnbench/settings.py`) contains these four
timed scenarios. No timing, throughput, memory, top-1 agreement, or KL value
was collected; the E2E correctness report tested **0 of 14 batches**.

| Official scenario | Status | Latency / throughput / peak memory | Reference agreement / KL |
|---|---|---|---|
| `prefill_b1_t4096` | NOT RUN | Not measured | Not run |
| `prefill_b8_t512` | NOT RUN | Not measured | Not run |
| `decode_b1_ctx512` | NOT RUN | Not measured | Not run |
| `decode_b32_ctx256` | NOT RUN | Not measured | Not run |

The requested additional cases B8×T4096 prefill, B1 decode at context 4096,
and B64 decode at context 1024 are **not** in the checked-in official scenario
list. They were not run either. Keep evaluator scenarios unchanged for the
challenge score; add those cases as a separate L4-only benchmark suite when an
authorized L4 becomes available.

## 5. Profiling and optimization

- NVIDIA profiling tools were not run; no CUDA context or Triton compilation
  was available.
- The source shows six launches in GDN prefill and tiled state work in GDN
  decode. These are inspection notes only, not measured bottleneck findings.
- The existing profiling and autotuning scripts returned pending reports with
  empty result sets. No occupancy, bandwidth, registers, shared-memory, launch
  overhead, or spill measurements exist.
- No optimization experiment was executed and no production kernel launch
  settings were changed. There is no before/after performance comparison.
- The existing GDN prefill scratch-lifetime optimization is prior work and
  remains pending GPU correctness and allocator measurement; its static byte
  estimates are not GPU memory evidence.

## 6. Commands executed and evidence

System-Python preflight and readiness-gated commands:

| Command | Outcome |
|---|---|
| `python scripts/l4_preflight.py` | BLOCKED, exit 2: no CUDA runtime, Triton, nvcc, or L4 |
| `python scripts/benchmark_l4_kernels.py` | PENDING, exit 2: 0 kernels / 0 shapes |
| `python scripts/validate_l4_kernels.py` | PENDING, exit 2: 0 kernels / 0 cases |
| `python scripts/validate_backbone_e2e.py` | PENDING, exit 2: 0/14 batches |
| `python scripts/profile_triton_kernels.py` | PENDING report; no profiling run |
| `python scripts/autotune_kernels.py` | PENDING report; no candidates tested |
| `modal run my_submission/modal_eval.py --mode preflight` | BLOCKED before remote function execution: Modal requires a payment method for L4 GPU functions. No L4 GPU was allocated. |
| `python -m unittest discover -s tests -v` | PASS: 51 total; 50 passed, 1 GPU-only test skipped |
| `git diff --check` | PASS |

Machine-readable evidence is in `l4_environment.json`,
`l4_kernel_benchmark.json`, `l4_kernel_validation.json`,
`backbone_e2e_correctness.json`, `kernel_profile.json`, and
`kernel_autotune.json`. The separate project venv preflight was also attempted;
that environment lacks the model-loading packages as well as CUDA/Triton.

## 7. Improvements and remaining blockers

No measured performance improvement can be claimed. Work in this phase
strengthened the L4-only readiness gate so another CUDA GPU cannot be
misreported as an L4, added driver-visible compute capability, and exposed
latency distribution/throughput/memory fields in the existing benchmark
reports.

Benchmark completion is blocked by:

1. No NVIDIA L4 is attached or authorized for this local host.
2. The Modal preflight attempt is rejected before GPU allocation because the
   account has no payment method enabled.
3. System PyTorch is CPU-only; CUDA and Triton are unavailable.
4. `nvcc` is unavailable. The displayed CUDA 13.1 value is driver
   compatibility, not a toolkit installation.
5. No CUDA correctness baseline exists, so launch tuning and optimization
   cannot safely begin.
6. The three requested extra E2E shapes are not part of official evaluator
   scenarios and need a separate benchmark invocation.

## 8. Reproduction and next steps

`my_submission/modal_eval.py` already configures an L4 image (CUDA 12.8,
Python 3.12, PyTorch 2.5.1, Triton 3.1.0) and a persistent model volume. The
latest preflight attempt was also rejected before the remote function started
because Modal requires a payment method for L4 GPU functions. After enabling
billing and confirming actual L4 allocation, run:

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode e2e-validate
modal run my_submission/modal_eval.py --mode benchmark
python scripts/profile_triton_kernels.py
python scripts/autotune_kernels.py
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json
```

Proceed to profiling/tuning only after all kernel checks pass. Add and run a
separate scenario suite for B8×T4096 prefill and the requested B1/context-4096
and B64/context-1024 decode cases without changing official evaluator settings.
Then update this report from the actual L4 JSON evidence and compare correctness,
latency, throughput, and peak allocated/reserved memory before and after each
optimization.
