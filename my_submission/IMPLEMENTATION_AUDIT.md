# GDN-Model Implementation Audit

**Audit date:** 2026-12-17  
**Repository baseline:** `main` at `2bcdfa95dabf2e4ddeabc42adb9ef8dfd0f2c9a5`  
**Target GPU:** NVIDIA L4 (24 GB), via `my_submission/modal_eval.py`

## Executive summary

The five required Triton kernel slots are implemented and connected through `my_submission/solution.py`. Historical RTX 3050 reports show all five passed their recorded correctness checks and reported meaningful speedups. Those measurements are hardware-specific and are not evidence of L4 performance.

The custom `Backbone` currently subclasses `SlotBackbone` and supplies the five custom kernels, but does not implement a distinct layer execution path, weight prepacking, or CUDA Graph decode. The largest remaining score opportunity is therefore twofold: validate and improve the kernel implementations on L4, and build an independently optimized end-to-end backbone.

No production kernel rewrite is recommended before target-GPU profiling. The first isolated experiment should focus on GDN prefill intermediate-buffer traffic and launch overhead. All alternatives should live in separate files and be gated by the official correctness evaluator and paired timing.

## 1. Scope and files inspected

Inspected:
- `CODEBASE.md`
- `evaluate.py`
- `profile_slots.py`
- `gdnbench/reference.py`
- `gdnbench/backbone.py`
- `gdnbench/model.py`
- `gdnbench/kernel_bench.py`
- `gdnbench/settings.py`
- `gdnbench/config.py`
- `my_submission/solution.py`
- `my_submission/kernels/gated_rmsnorm.py`
- `my_submission/kernels/conv1d_decode.py`
- `my_submission/kernels/conv1d_prefill.py`
- `my_submission/kernels/gdn_decode.py`
- `my_submission/kernels/gdn_prefill.py`
- `my_submission/modal_eval.py`
- `my_submission/BENCHMARK_NOTES.md`
- Saved per-kernel RTX 3050 score files and baseline reports.

The repository contains `GDN_Kernel_Challenge.pdf`, but its binary contents were not accessible through the connected text-only GitHub file interface used during this audit. The detailed PDF-specific clauses are not independently verified here. The source-level audit uses `CODEBASE.md` and `gdnbench/settings.py`.

## 2. Existing implementation inventory

| Component | Current implementation | Audit finding |
|---|---|---|
| Gated RMSNorm | Fused Triton row kernel | Implemented; FP32 reduction/math, BF16 output |
| Conv1D decode | Triton fused causal update | Implemented; updates conv state in place |
| Conv1D prefill | Triton sliding-window kernel | Implemented; extracts exact BF16 state |
| GDN decode | Column-tiled Triton recurrence | Implemented; FP32 recurrent state |
| GDN prefill | Multi-stage chunkwise Triton pipeline | Implemented; several full-size temporary buffers |
| Backbone | `SlotBackbone` subclass | No custom layer execution, prepacking, or graph capture yet |
| Modal runner | L4 configuration | Implemented; requests `gpu="L4"` |
| Profiling | Slot ablation and evaluator | Available |
| Reports | Benchmark notes and score JSONs | Historical local evidence exists; requested five final reports are not present |

### GDN prefill pipeline

The current implementation launches six stages:
1. Preparation: Q/K/V normalization/layout, cumulative gate and beta.
2. Chunkwise KKT matrix construction.
3. 64x64 lower-triangular inverse via 16x16 block operations.
4. U/W transforms.
5. Sequential chunk recurrence, producing H/VN and final state.
6. Chunkwise output calculation.

It materializes Q, K, V, cumulative gates, beta, A, inverse, U, W, H, VN, output and final state. This is a clear intermediate-memory and launch-count investigation target, but actual bottleneck attribution on L4 still requires profiling.

### GDN decode pipeline

The kernel tiles the recurrent state by value columns and performs decay, delta update and readout in one invocation. It reduces repeated whole-state memory passes. Configuration currently changes warp count based on whether B is <=64, while BLOCK_V stays at 32. This needs systematic L4 tuning for batch 1, 32, 64, 256 and 512. Current official timed shapes only include B=1, 32 and 256; B=64/512 are additional engineering tests, not listed kernel score shapes.

### Backbone

The custom class constructs `Slots` and passes them to `SlotBackbone`. The organizer `Qwen35` path still performs projections, attention, MLPs, residuals, normalization and LM head through ordinary PyTorch calls. The interface contract is:
- `__init__(weights, dims)`
- `prefill(input_ids, max_len)` -> [B, vocab] logits
- `decode(input_ids)` -> [B, vocab] logits

A custom implementation must preserve cache semantics, token-level outputs, and support the official limits.

## 3. Benchmark workload and contracts

From `gdnbench/settings.py`:

| Kernel | Timed shapes |
|---|---|
| conv1d_prefill | (1,4096), (4,2048), (1,16384) |
| gdn_prefill | (1,4096), (4,2048), (1,16384) |
| conv1d_decode | B=1, 32, 256 |
| gdn_decode | B=1, 32, 256 |
| gated_rmsnorm | N=16, 4096, 65536, 262144 |

Correctness-only shapes additionally include short and irregular sequences, e.g. T=1, 3, 37, 64 and 1000. Real activations are also recorded and checked.

Important contracts:
- Inputs are contiguous CUDA tensors.
- Only documented recurrent/conv state inputs may be mutated in place.
- GDN decode state is FP32 and must be updated exactly in place as part of output correctness comparison.
- GDN prefill final state is FP32; output is input dtype.
- Do not synchronize the host inside slot functions.
- Do not change organizer reference, settings, evaluator or tolerances.

E2E settings:
- Maximum batch: 64.
- Maximum prompt: 4096.
- Maximum decode steps: 256.
- Minimum top-1 agreement: 0.98.
- Maximum mean KL: 1e-2.
- Scenarios: prefill B1/T4096, prefill B8/T512, decode B1/context512, decode B32/context256.

The score evaluator checks every output and mutated state, uses the reference kernels for correctness, and uses paired/interleaved GPU timing for kernel comparisons. End-to-end correctness includes tie-aware top-1 agreement and KL sanity checks.

## 4. Historical RTX 3050 evidence (not L4)

The committed `BENCHMARK_NOTES.md` identifies the local GPU as NVIDIA GeForce RTX 3050 A Laptop GPU (4 GB), PyTorch 2.7.1+cu128 and Triton 3.3.1.

Recorded kernel speedups:
- gated_rmsnorm: 9.69x
- conv1d_decode: 4.90x
- conv1d_prefill: 28.06x
- gdn_decode: 6.32x
- gdn_prefill: 8.31x

The saved individual score files report the tested cases as passed. The GDN prefill report contains nonzero but in-tolerance BF16 differences; decode state error is substantially smaller than its stated threshold.

Important interpretation: `baseline_local.json` is a baseline-versus-baseline run, so its kernel speedups are around 1x by design. It should not be mistaken for the optimized submission results. Historical kernel speedups are in the individual `score_*_local.json` reports and the benchmark notes.

The baseline slot profiler notes recorded:
- Prefill B1/T4096: ~56.2% slot share; GDN prefill ablation cost ~546 ms.
- Prefill B8/T512: ~68.6% slot share; GDN prefill ablation cost ~514 ms.
- Decode B1/context512: ~48.6% slot share; GDN decode ablation cost ~11 ms.
- Decode B32/context256: ~55.1% slot share; GDN decode ablation cost ~52 ms.

These are historical RTX 3050 profiling results. Slot-ablation costs are estimates in the original pipeline, not isolated kernel measurements, and should not be compared directly to per-kernel timings.

Historical baseline-vs-baseline E2E correctness passed on the development set. One recorded B32 decode local candidate experienced a 4 GB VRAM paging note, so that timing is not a reliable proxy for L4.

## 5. Performance bottleneck assessment

### GDN prefill
Likely investigation targets:
- Many intermediate allocations and global-memory round trips.
- Six-launch pipeline overhead, especially shorter prompts.
- FP32 A matrix and BF16 inverse/intermediate layouts.
- Tensor Core use in the chunk matrix products.
- Sequential chunk recurrence and its register footprint.
- Masked tail handling and padded tokens.

No specific one of these is declared the bottleneck until L4 profiling shows it.

### GDN decode
Likely investigation targets:
- State matrix bytes read/written per token.
- CTA count and occupancy as batch size changes.
- Register usage for the D x BLOCK_V tile.
- Warp count and BLOCK_V tuning.
- Repeated projection/activation overhead outside the kernel in E2E decode.

### Backbone
Likely investigation targets:
- Many eager PyTorch operations per layer.
- Multiple projection launches and intermediate tensors.
- Temporary allocations and allocator pressure.
- CPU dispatch/launch overhead during autoregressive decode.
- KV and recurrent-state allocation strategy.
- Untuned attention/MLP and LM head path.

## 6. Numerical correctness and precision risks

| Area | Risk | Reason |
|---|---|---|
| GDN prefill | High | Chunkwise triangular inversion and BF16 intermediate rounding |
| GDN decode | Medium | FP32 recurrent state must remain numerically stable over long decode |
| Conv1D decode | Medium | In-place packed state update must preserve exact state |
| Conv1D prefill | Low–medium | Causal boundary conditions and exact final-state extraction |
| Gated RMSNorm | Low–medium | FP32 reduction and BF16 rounding |
| Custom backbone | High | Small logit changes can alter token selection; cache errors compound |

Tolerances in settings.py:
- GDN prefill output: rel L2 1.5e-2, max relative 3e-2.
- GDN prefill state: rel L2 1.5e-2, max relative 2.5e-2.
- GDN decode output: rel L2 1e-2, max relative 2e-2.
- GDN decode state: rel L2 1e-3, max relative 2e-3.
- E2E top-1 >=0.98 and mean KL <=1e-2.

The prefill triangular inverse and BF16 intermediates deserve special attention. Maintain FP32 for the recurrent state and sensitive gate/accumulation math unless an experiment demonstrates correctness on all cases. Do not loosen tolerances.

## 7. NVIDIA L4 compatibility assessment

The Modal runner requests `gpu="L4"`, uses a CUDA 12.8 devel base image, installs PyTorch and other dependencies, and saves the resulting JSON report locally. The code path exists, but the audit has not executed it.

Not verified on L4:
- Triton compilation, launch and correctness for all five kernels.
- Actual register counts, occupancy, memory bandwidth and Tensor Core utilization.
- Per-shape latency and speedup.
- E2E top-1 agreement and KL.
- CUDA Graph capture/replay behavior.
- Memory headroom for larger batch/prompt combinations.

Do not label any measurement as L4 until the Modal runner has executed successfully and the report includes GPU name, CUDA, PyTorch and Triton versions, date, correctness and timings.

## 8. Prioritized optimization roadmap

1. **GDN prefill (first experiment):** Profile per-stage time and memory on L4; then test isolated reductions in intermediate traffic, fusion opportunities and tile/warp configuration.
2. **Custom backbone:** Implement a real independent execution path preserving all model operations and interface. Prepack weights outside timed execution; reduce temporary tensors and launch count.
3. **GDN decode:** Benchmark BLOCK_V and warp variants across B=1/32/64/256/512; capture registers, occupancy and state traffic.
4. **CUDA Graph decode:** Only after static cache/state buffers and deterministic address management are implemented. Verify that every replay consumes the latest input and updates state exactly once.
5. **Conv1D/RMSNorm:** Revisit only when L4 per-kernel or E2E profiling identifies meaningful headroom.
6. **Documentation and final validation:** Record reproducible baseline and candidate comparisons, all correctness checks, environment metadata and limitations.

## 9. First recommended implementation experiment

Create `my_submission/kernels/gdn_prefill_v2.py` as an isolated variant; keep the production file unchanged.

Experiment sequence:
- E0: Capture L4 baseline timings and stage-wise profile for the current six-stage pipeline.
- E1: Remove a redundant intermediate copy or layout materialization, if the profiler confirms it exists on the critical path.
- E2: Fuse compatible chunk-local preparation work.
- E3: Evaluate alternative triangular-solve implementation while preserving FP32 accumulation where needed.
- E4: Tune BLOCK_V, warps and stages using measured occupancy/register data.
- E5: Compare per-stage timings, total latency, peak memory and all correctness cases.

Test progression:
1. Tiny/irregular and all official correctness shapes.
2. Recorded real activations.
3. Full individual kernel timing.
4. End-to-end top-1/KL and latency.
5. Full official evaluation.

Adopt a variant only if it passes correctness and improves the relevant L4 timing. No performance claim is made in this audit.

## 10. Execution limitations and next steps

This audit was performed through repository source and saved reports. No CUDA device or Triton runtime was available in the execution environment, and no Modal workload was launched. Therefore no code implementation or live correctness test was claimed.

The audit branch intentionally contains documentation only. The first code change should be a separately reviewed GDN prefill experiment after collecting L4 baseline/profile evidence.