# Phase 4: Benchmark Automation

## Status

The local automation and result/reporting path is implemented. The current
machine has CPU-only PyTorch, no Triton runtime, and no available NVIDIA L4
CUDA execution, so this phase has **not** produced GPU correctness, latency, or
VRAM measurements. GPU cases remain `PENDING`; a run is marked `BLOCKED` when
the shared L4 preflight cannot pass.

## Existing runners reused

The CLI wraps the existing benchmark entry points instead of reimplementing
their timing or correctness logic:

| Suite | Existing runner | Coverage |
|---|---|---|
| Kernel | `scripts/benchmark_l4_kernels.py` and `scripts/l4_pipeline.py` | All five kernels and the 16 official `BENCH_SHAPES` from `gdnbench/settings.py`; official correctness checks gate timing. |
| End-to-end | `evaluate.py --e2e-only` and `gdnbench/e2e_bench.py` | The four official `E2E_SCENARIOS`, official top-1/KL/finite-logit correctness checks, paired timing, throughput, and per-scenario CUDA peak memory. |
| Memory | `scripts/benchmark_gdn_memory_lifetime.py` | The existing baseline/optimized GDN-prefill scratch-lifetime experiment on the three official GDN-prefill benchmark shapes. |

`gdnbench/settings.py`, the evaluator thresholds, and the Modal runner are not
modified or invoked. The E2E runner’s existing quick/full round counts are
recorded. The kernel timing configuration records the existing warmup,
estimate, repetition bounds, and quick/full target duration. The standalone
memory experiment currently focuses on GDN prefill; kernel and E2E result
documents also retain the peak-memory figures produced by their own runners.

## CLI

Run all suites (full timing; no Modal submission):

```powershell
python scripts\benchmark_automation.py run --suite all --submission my_submission
```

Run one suite, optionally with the evaluator’s shorter development timings:

```powershell
python scripts\benchmark_automation.py run --suite kernel --submission my_submission
python scripts\benchmark_automation.py run --suite e2e --submission my_submission
python scripts\benchmark_automation.py run --suite memory --submission my_submission
python scripts\benchmark_automation.py run --suite all --submission my_submission --quick
```

Each invocation creates a unique short UTC day-key folder under
`my_submission/reports/benchmarks/` (the full UTC timestamp is in each JSON;
a suffix distinguishes same-day runs). It contains
`kernel_benchmark_results.json`, `e2e_benchmark_results.json`,
`memory_benchmark_results.json`, `benchmark_summary.json`, and
`benchmark_report.md`. Existing reports are not overwritten. Raw evaluator
JSON and logs are archived in `raw/` when the L4 preflight passes and a runner
is executed.

Validate one normalized JSON file or all top-level JSON files in a run folder,
or regenerate the Markdown report:

```powershell
python scripts\benchmark_automation.py validate my_submission\reports\benchmarks\<RUN_ID>
python scripts\benchmark_automation.py report --run-dir my_submission\reports\benchmarks\<RUN_ID>
```

Compare the reference and optimized sides from the same paired run, or compare
compatible runs archived separately:

```powershell
$run = "my_submission\reports\benchmarks\<RUN_ID>"
python scripts\benchmark_automation.py compare `
  --baseline "$run\kernel_benchmark_results.json" `
  --optimized "$run\kernel_benchmark_results.json" `
  --baseline-side baseline --optimized-side optimized `
  --out "$run\kernel_comparison.json"
```

Comparison refuses mismatched hardware/software metadata, input/configuration
mismatches, and cases where either required side did not pass correctness.
Speedup is `baseline_ms / optimized_ms`; latency reduction is
`((baseline_ms - optimized_ms) / baseline_ms) * 100`; throughput is processed
items divided by optimized execution time. Kernel throughput units distinguish
tokens, sequences, and RMSNorm rows; E2E throughput is tokens/second.

## Result schema

Normalized category results use schema version 1 and include:

- UTC generation time, run ID, Git commit/branch/dirty state, observed hardware
  name and memory, CUDA build/toolkit, PyTorch, Triton, Python, and whether the
  observed accelerator matches the L4 target.
- A top-level result status and data origin (`measured` or `not_measured`).
- Per-case identity, official shape/scenario, batch and sequence dimensions,
  dtype, benchmark configuration, correctness status, and error information.
- Separate baseline/reference and optimized measurements. Latency samples not
  exposed by the existing evaluator remain null; E2E min/max/mean/p95 are not
  inferred from the reported median.
- Throughput and measured CUDA peak allocated/reserved memory where available.
  The kernel runner exposes per-call peak *extra* allocated/reserved memory;
  E2E and the standalone memory experiment expose their own peak definitions.
  GDN-prefill memory deltas and percentage reductions are included when both
  sides have measurements.

Statuses are `PENDING`, `BLOCKED`, `SKIPPED`, `PASSED`, or `FAILED`. For a
blocked L4 preflight, each requested case is `PENDING`, its latency/memory
fields are null, and the result-level status is `BLOCKED`. A category not
selected by a single-suite command is `SKIPPED`. Missing values are never
written as zero.

## Correctness and memory gating

- Kernel timings are copied only from the L4 runner after its official
  `gdnbench/reference.py` checks pass. A failed correctness case cannot retain
  a timing even if a malformed runner payload includes one.
- E2E timing is retained only if the official evaluator’s finite-logit,
  tie-aware top-1, and mean-KL checks pass with the thresholds in
  `gdnbench/settings.py`.
- The memory-lifetime suite checks both implementations against the official
  reference and checks matching output/state before measuring. Its
  `peak_allocated_bytes` and `peak_reserved_bytes` are measured by PyTorch CUDA
  allocator APIs; its `estimated_peak_temporary_bytes` is a derived estimate,
  not separately measured VRAM.
- Static tensor-lifetime estimates are deliberately not merged with GPU
  measurements.

## Environment and limitations

The shared L4 preflight requires CUDA-enabled PyTorch, Triton, required model
dependencies and checkpoint files, a passing CUDA/Triton smoke test, and an
NVIDIA L4. Driver-visible hardware alone is insufficient: an RTX 3050 with
CPU-only PyTorch remains blocked. The automation never launches Modal or
changes billing configuration.

The evaluator currently provides per-shape kernel min/median/max/mean/p95
latencies and repetitions. E2E exposes medians and round-derived throughput,
but not raw latency distributions; those unavailable statistics stay null.
The standalone memory-lifetime suite covers GDN prefill scratch lifetimes,
not an independent A/B memory suite for every kernel. E2E and kernel reports
retain their own runner-provided memory measurements.

The local automation tests use clearly marked synthetic fixtures only for
schema and formula logic. They are not benchmark evidence and do not establish
GPU correctness or performance.
