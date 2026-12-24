# Phase 4: NVIDIA L4 Execution Checklist

Use this checklist only in an authorized NVIDIA L4 environment. No Modal or
paid GPU job is started by the local automation.

## Before execution

- [ ] Use a dedicated NVIDIA L4 host with enough free VRAM for the model and
  evaluator. Do not substitute RTX 3050 results for L4 results.
- [ ] Install the repository-compatible CUDA-enabled PyTorch, Triton,
  `safetensors`, and `huggingface_hub` dependencies.
- [ ] Make the complete Qwen3.5-0.8B checkpoint available locally, and set
  `GDN_MODEL_PATH` if it is outside the Hugging Face cache.
- [ ] Ensure the checkout, submission, and evaluator settings are the intended
  versions. Record the commit SHA and leave official `gdnbench/settings.py`
  thresholds unchanged.
- [ ] Run the L4 preflight and confirm its status is `READY`, it identifies an
  NVIDIA L4, and the CUDA/Triton smoke test passes:

  ```powershell
  python scripts\l4_preflight.py
  ```

  If the preflight is blocked, stop. Do not interpret driver-visible GPU
  information as proof that CUDA or Triton can run.

## Run complete official measurements

Run all suites in full mode. Do not use `--quick` for final performance
evidence:

```powershell
python scripts\benchmark_automation.py run --suite all --submission my_submission
```

This invokes the five-kernel runner, official E2E evaluator, and GDN-prefill
memory-lifetime runner in sequence, after the L4 readiness check. It does not
invoke Modal. The output prints a unique run ID and archive directory.

Individual suites can be run when needed:

```powershell
python scripts\benchmark_automation.py run --suite kernel --submission my_submission
python scripts\benchmark_automation.py run --suite e2e --submission my_submission
python scripts\benchmark_automation.py run --suite memory --submission my_submission
```

For debugging only, the runners’ shorter timing mode is available via
`--quick`; label such reports as quick and do not substitute them for full
measurements.

## Inspect and validate

Set the run folder printed by the command, then validate every normalized JSON
file and regenerate the Markdown report:

```powershell
$run = "my_submission\reports\benchmarks\<RUN_ID>"
python scripts\benchmark_automation.py validate $run
python scripts\benchmark_automation.py report --run-dir $run
```

Check all of the following before interpreting results:

- [ ] Kernel cases contain the exact 16 official benchmark shapes and their
  reference/optimized correctness statuses are `PASSED`.
- [ ] E2E includes only the four official scenarios and records official
  top-1, KL, and finite-logit outcomes; all correctness thresholds pass.
- [ ] Timed cases contain non-null latency/repetition data. E2E latency
  min/max/mean/p95 remain null unless the official runner begins emitting
  those raw statistics.
- [ ] Throughput is in the matching unit and is calculated from the same
  configuration and measured latency.
- [ ] Allocated/reserved peaks are from CUDA allocator APIs. Static estimates
  are not labeled as VRAM measurements.
- [ ] Any OOM or runner error is visible as `FAILED` with an error; missing
  fields remain null, never zero.
- [ ] Hardware, memory, CUDA, PyTorch, Triton, Python, commit, and branch
  metadata match the actual run environment.
- [ ] `raw/` runner JSON/logs are retained with the normalized reports.

## Compare compatible runs

The result files from a paired run contain baseline and optimized timing on
matching inputs. The same normalized file can be used for both sides:

```powershell
python scripts\benchmark_automation.py compare `
  --baseline "$run\kernel_benchmark_results.json" `
  --optimized "$run\kernel_benchmark_results.json" `
  --baseline-side baseline --optimized-side optimized `
  --out "$run\kernel_comparison.json"
```

Only compare runs with identical hardware/software metadata and matching
case/configuration. The comparison command refuses mismatches and excludes
incorrect cases. Keep separate archives for separate commits or conditions;
do not replace existing run directories.
