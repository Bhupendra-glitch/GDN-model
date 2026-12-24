# Remaining Work Plan — GDN GPU Optimization Project

**Generated:** 2026-12-24 (UTC)  
**Repository:** `https://github.com/Bhupendra-glitch/GDN-model`  
**Target Benchmark GPU:** NVIDIA L4 (24 GB VRAM, Ada Lovelace SM 8.9, 58 SMs, 48 MiB L2, ~300 GB/s memory bandwidth)

> **Honesty notice:** Static inspection, CPU reference checks, and CPU/mock unit tests do **not** establish Triton compilation, GPU correctness, or L4 performance. Historical RTX 3050 A Laptop GPU measurements exist in `my_submission/score_*_local.json` and `my_submission/BENCHMARK_NOTES.md`, but they are non-L4 results from an earlier PyTorch 2.7.1+cu128 / Triton 3.3.1 environment and are **not** valid L4 evidence.

---

## 1. Current Implementation Status

| Component | Path | Code Implementation | CPU / Static Verification | L4 GPU Validation |
|---|---|---|---|---|
| Submission entry point | `my_submission/solution.py` | Implemented (all 5 slots + `Backbone`) | AST/mock tests pass | **PENDING** |
| Custom backbone | `my_submission/custom_gdn_prefill.py` | Implemented (`CustomGDNModel`, in-place residual `h.add_(x)`) | Mock & tiny-model tests pass | **PENDING** |
| `gdn_prefill` kernel | `my_submission/kernels/gdn_prefill.py` | Implemented (6-stage chunked Triton, `CHUNK=64`, early scratch release + `gdn_prefill_baseline`) | Static audit + AST lifetime tests pass; **bugs G1/G2 found** | **PENDING** |
| `gdn_decode` kernel | `my_submission/kernels/gdn_decode.py` | Implemented (fused column-tiled Triton, in-place fp32 state) | Static audit; **bug D1 guard missing** | **PENDING** |
| `gated_rmsnorm` kernel | `my_submission/kernels/gated_rmsnorm.py` | Implemented (fused fp32 reduction Triton, non-Po2 `D` masked) | Static audit; **minor guard gap R3** | **PENDING** |
| `conv1d_prefill` kernel | `my_submission/kernels/conv1d_prefill.py` | Implemented (`K=4` `uint64` packed sliding-window Triton + reference fallback) | Static audit; **guards CP3 missing** | **PENDING** |
| `conv1d_decode` kernel | `my_submission/kernels/conv1d_decode.py` | Implemented (`K=4` `uint64` packed batch-dispatched Triton + generic Triton fallback) | Static audit; **bugs CD2/CD3 found** | **PENDING** |
| Modal L4 runner | `my_submission/modal_eval.py` | Implemented (CUDA 12.8, Py3.12, torch 2.5.1, triton 3.1.0, L4, HF volume) | Checkpoint shard guard tested | **BLOCKED (Modal payment method required)** |
| Evaluation & bench harness | `evaluate.py`, `gdnbench/`, `profile_slots.py` | Complete (untouched official copy + throughput/peak-mem fields) | Tested via unit tests | **PENDING** |
| Validation & profiling scripts | `scripts/*.py` | Complete (preflight, kernel validate, E2E validate, bench, memory A/B, profile, autotune) | CPU tests pass | **PENDING** |
| Unit tests | `tests/*.py` | 52 existing tests (51 CPU pass, 1 GPU skipped) | `51 passed, 1 skipped` | **PENDING** |
| Submission one-pagers & deck | `docs/*.pdf` (required by challenge PDF §7) | **Missing** | N/A | Requires measured L4 numbers |

---

## 2. Missing Functionality & Gaps

1. **Missing GPU/Triton execution environment:** Active host Python (`3.13.1`) has `torch 2.7.0+cpu`, no `triton`, no `nvcc`, and only an RTX 3050 A Laptop GPU (4094 MiB) visible to `nvidia-smi`. Modal L4 preflight previously failed before GPU allocation due to missing payment method.
2. **Missing extra E2E scenario runner:** The mission requests 5 E2E scenarios (`prefill_b1_t4096`, `prefill_b8_t512`, `prefill_b8_t4096`, `decode_b1_ctx4096`, `decode_b64_ctx1024`), whereas `gdnbench/settings.py` and `GDN_Kernel_Challenge.pdf` §8 define 4 official scenarios (`prefill_b1_t4096`, `prefill_b8_t512`, `decode_b1_ctx512`, `decode_b32_ctx256`). A separate runner (`scripts/benchmark_extra_e2e.py`) is needed so `gdnbench/settings.py` remains unmodified.
3. **Missing comprehensive GPU kernel test matrix:** Current GPU test only covers `gdn_prefill` lifetime on 3 bf16 shapes. Missing automated GPU tests for FP16, FP32, non-power-of-two `D`, `K != 4`, unaligned pointers, non-contiguous inputs, 256-step decode drift, prefill→decode state handoff, and non-default CUDA stream ordering.
4. **Missing per-kernel validation reports & root `reports/` documentation:** Reports currently live only under `my_submission/` without individual per-kernel reports or unified `reports/` deliverables.
5. **Missing `bf16`/`uint64` Triton smoke test in preflight:** `_cuda_triton_smoke_test()` only compiles a `float32` `add_one` kernel, missing the `uint16`/`uint64` pointer & `bitcast=True` features critical to `conv1d_prefill`/`conv1d_decode` on Modal's Triton 3.1.0.
6. **Missing true Backbone optimizations (Part 2):** `CustomGDNModel` currently only replaces residual allocation with `h.add_(x)`; all projections, RMSNorms, RoPE, MLP, SDPA, and LM head still run eagerly in PyTorch without projection fusion, weight prepacking, or CUDA graphs.
7. **Missing official submission PDFs & presentation (`GDN_Kernel_Challenge.pdf` §7):** One-page PDF per optimized kernel (`docs/<kernel>.pdf`), `docs/backbone.pdf`, final presentation, and `my_submission/requirements.txt` (if extra deps are needed).

---

## 3. Known Bugs and Risks Identified in Static Audit

| ID | Kernel / Area | Severity | Description | Planned Action |
|---|---|---|---|---|
| **G1** | `gdn_prefill.py` | **Medium** | 7 `tl.dot(...)` calls in `_chunk_uw_kernel`, `_chunk_fwd_h_kernel`, and `_chunk_fwd_o_kernel` omit `allow_tf32=False`, causing silent TF32 Tensor Core downgrade on FP32 inputs (unlike `_chunk_kkt_kernel` and `_solve_tril_64x64_kernel`). | Fix now (no effect on BF16/FP16; preserves exact IEEE FP32). |
| **G2** | `gdn_prefill.py` | **Medium** | `tl.arange(0, D)` fails for non-power-of-two `D`, and `D // BLOCK_V` drops columns or launches 0 blocks when `D % 32 != 0` or `D < 32`. Also lacks `is_cuda` / `is_contiguous` / `T == 0` guard. | Add safe fallback to `reference.gdn_prefill` now. |
| **G3** | `gdn_prefill.py` | **Low-Med** | Historical RTX 3050 run had `real activations #2` `o` `max_rel = 1.32e-2` vs limit `3.0e-2` (2.27x margin, slightly below the PDF's 3x rule-of-thumb) due to bf16 `h_buf`/`vn_buf`/`S.to(bf16)`. | Re-measure on L4 across dev/stress sets; test fp32 `S` or `h_buf` only if margin shrinks. |
| **G5** | `gdn_prefill.py` | **Medium** | FP16 intermediates (`Tinv_buf`, `u_buf`, `w_buf`, `h_buf`, `vn_buf`) risk overflow on large values (FP16 max = 65504). | Test FP16 explicitly in GPU test suite; promote intermediates to fp32/bf16 if needed on L4. |
| **G7** | `gdn_prefill.py` / `conv1d_*.py` | **Low** | `int32` element offsets (e.g. `B*T*C` = 1.61B at `B=64, T=4096, C=6144`, fits `< 2.147B` but near limit for larger shapes). | Document; promote to `tl.int64` if extending past challenge limits. |
| **D1** | `gdn_decode.py` | **Medium** | `tl.arange(0, D)` fails for non-power-of-two `D`; lacks `is_cuda` / `is_contiguous` guard. | Add safe fallback to `reference.gdn_decode` now. |
| **R3** | `gated_rmsnorm.py` | **Low-Med** | Lacks `is_cuda` / `is_contiguous` / `N == 0` guard (0-row tensor launches 0-block grid). | Add safe guard / empty return now. |
| **CP1 / CD1** | `conv1d_prefill.py`, `conv1d_decode.py` | **High (risk)** | Both use `torch.uint16` / `torch.uint64` views + Triton `uint64` pointers + `bitcast=True`. Verified on RTX 3050 (`torch 2.7.1 + triton 3.3.1`), **unverified on Modal (`torch 2.5.1 + triton 3.1.0`)**. | Add `bf16` + `uint64` + `bitcast=True` smoke test to `l4_pipeline.py`; test first thing on Modal L4. |
| **CP3 / CD3** | `conv1d_prefill.py`, `conv1d_decode.py` | **Low-Med** | Fast paths omit `is_cuda`, `is_contiguous`, and (`T > 0`) checks. | Add guards now. |
| **CD2** | `conv1d_decode.py` | **Medium** | `_conv1d_decode_generic_kernel` stores `xv` without casting to `S_ptr.dtype.element_ty`, diverging from `reference.py` line 51 on mixed dtypes. | Fix cast now. |
| **CD4** | `conv1d_decode.py` | **Perf (L4)** | At `B=1, C=6144, BLOCK_C=128`, grid has 48 blocks on L4's 58 SMs (10 SMs idle). | Sweep `BLOCK_C=64` (96 blocks) on L4 after correctness. |
| **R2** | `gated_rmsnorm.py` | **Perf (L4)** | For `N > 131072`, `BLOCK_R=1, num_warps=4` maps 128 threads to 128 bf16 elements (1 elem/thread, no 128-bit vector load). | Sweep `BLOCK_R=4,8,16` on L4 after correctness. |
| **CFG1** | `modal_eval.py` | **Low-Med** | `nvidia/cuda:12.8.0-devel-ubuntu22.04` installs PyTorch `2.5.1` (default PyPI wheel is cu124); image built cleanly previously, but runtime CUDA/Triton compatibility has not executed on L4 yet. | Verify in `--mode preflight` once Modal billing is authorized. |
| **DOC1** | Root vs `my_submission/` | **Low** | Prior reports live under `my_submission/`; `README.md` and `CODEBASE.md` cite 4 E2E scenarios while user mission lists 5. | Reconcile explicitly in `reports/` without touching `gdnbench/settings.py`. |

---

## 4. GPU Validation Requirements (Target: NVIDIA L4, 24 GB)

Before claiming any kernel, E2E, memory, or benchmark result on L4:

1. **Preflight `READY`:** `nvidia-smi` and `torch.cuda.get_device_name(0)` must identify `NVIDIA L4`, `torch.cuda.is_available() == True`, compatible `triton` imported, CUDA+Triton smoke tests (`float32` add, `bfloat16` + `uint64` view/bitcast) `PASS`, and `Qwen/Qwen3.5-0.8B` checkpoint (`config.json` + all indexed safetensors shards) loaded cleanly.
2. **Kernel correctness (all 5 slots):** Pass all `CHECK_SHAPES`, `BENCH_SHAPES`, recorded real activations, additional edge cases (FP16/BF16/FP32, non-Po2 `D`, `K!=4`, 256-step decode), input immutability, in-place state pointer identity, and re-check during timing + stale-buffer check against `gdnbench/reference.py` and `gdnbench/settings.py:TOLERANCES`.
3. **E2E correctness:** Pass all 14 batches in `data/dev_test_set.json` (1,712 positions) with tie-aware `top-1 >= 0.98`, `mean KL <= 1e-2`, finite logits, exact cache layout/reset/update checks, and prefill→decode transitions. Also run stress tests across `B ∈ {1, 8, 32, 64}`, `T ∈ {1, 2, 3, 63, 64, 65, 512, 4096}`, and 256 decode steps.
4. **Memory A/B:** Run `scripts/benchmark_gdn_memory_lifetime.py` after correctness passes; record measured `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` before and after (never substitute static estimates).
5. **Official & extra benchmarks:** Run full (non-`--quick`) `evaluate.py my_submission`, `scripts/benchmark_l4_kernels.py`, and `scripts/benchmark_extra_e2e.py`.

---

## 5. Performance Optimization Opportunities (Post-Correctness, L4-Specific)

L4 hardware reference: **58 SMs, 48 MiB L2 cache, ~300 GB/s GDDR6 bandwidth, SM 8.9 Ada Tensor Cores**.

| Priority | Target | Hypothesis | Expected Impact |
|---|---|---|---|
| **P1** | `gdn_prefill` | **Reuse `u_buf` in-place for `vn_buf`** inside `_chunk_fwd_h_kernel` (`u_i` is read once before `vn_i` is written for chunk `i`). | Eliminates 1 `[B,H,T_pad,D]` buffer (-16 MiB at `1x4096`, -64 MiB at `1x16384`) and improves L2 locality. |
| **P1** | `gdn_prefill` | **Fuse `_chunk_kkt_kernel` + `_solve_tril_64x64_kernel` (+ optionally `_chunk_uw_kernel`)**. | Eliminates `A_buf` (fp32: 16–64 MiB), `Tinv_buf` (8–32 MiB), and 1–2 kernel launches. |
| **P1** | `gdn_prefill` | **Fuse `_chunk_fwd_h_kernel` + `_chunk_fwd_o_kernel`** (especially when `B*H*(D/BLOCK_V)` fills 58 SMs, e.g., `B >= 2` or `BLOCK_V=16`) or sweep `BLOCK_V ∈ {16, 32, 64}`, `num_warps ∈ {2, 4, 8}`, `num_stages ∈ {1, 2, 3}`. | Eliminates `h_buf` (32–128 MiB) DRAM round-trip. Must verify register spill & occupancy on L4. |
| **P1** | `gdn_decode` | **Sweep `BLOCK_V ∈ {8, 16, 32, 64}` and `num_warps ∈ {1, 2, 4}`** per batch size (`B=1` currently launches 64 blocks on 58 SMs; `BLOCK_V=16` = 128 blocks, `BLOCK_V=8` = 256 blocks). Also compare L2 eviction policies (`evict_first` vs default) for `B=32` (32 MiB single-layer state fits in 48 MiB L2; 18-layer E2E is 576 MiB). | Better SM occupancy at `B=1`; peak HBM utilization (~300 GB/s) at `B=32/256`. |
| **P2** | `Backbone` (Part 2, 40 pts) | **CUDA Graphs for decode** (static preallocated KV/conv/SSM buffers, captured per batch size) + **fused projections** (`qkv+z+a+b` in GDN, `q+k+v` in attention, `gate+up` in MLP) + **fused `rmsnorm_zc` / RoPE / SwiGLU Triton kernels** + remove redundant `.contiguous()` calls. | Huge E2E win on `decode_b1_ctx512` (host-launch bound: ~51% non-slot time in historical RTX 3050 profile) and prefill. |
| **P2** | `conv1d_prefill` | Sweep `CHUNK_T ∈ {16, 32, 64}`, `BLOCK_C ∈ {64, 128, 256}`, `num_warps ∈ {2, 4, 8}`, `num_stages ∈ {1, 2}`, and write `conv_state` from already-loaded loop registers instead of reloading last 4 tokens. | Higher bandwidth utilization & fewer global loads on tail chunk. |
| **P2** | `conv1d_decode` | At `B=1`, switch `BLOCK_C=128` (48 blocks, 10 SMs idle on L4) → sweep `BLOCK_C ∈ {32, 64, 128}`; sweep `(BLOCK_C, BLOCK_B, num_warps)` for `B=32, 256`. | Full SM utilization at `B=1`. |
| **P3** | `gated_rmsnorm` | At `N=262144` (`> 131072`), replace `BLOCK_R=1, num_warps=4` with swept `BLOCK_R ∈ {4, 8, 16}`, `num_warps ∈ {2, 4, 8}` for 128-bit vectorized loads. | Better HBM bandwidth saturation on large `N`. |

---

## 6. Prioritized Execution Plan

| Phase | Tasks | Can Execute Locally (No L4)? | Status |
|---|---|---|---|
| **Phase 1** | Audit repo, `gdnbench`, all 5 kernels, scripts, tests, reports; write `reports/REMAINING_WORK_PLAN.md`. | Yes | **DONE** |
| **Phase 2** | Re-run local preflight, add `bf16` + `uint64` Triton smoke test to `l4_pipeline.py`, verify Modal billing blocker without incurring charges. | Partial (local preflight + smoke-test prep) | In progress |
| **Phase 3** | Fix static bugs (G1, G2, D1, R3, CP3, CD2, CD3), add static safety tests + comprehensive GPU kernel test suite + CPU reference math check, write 5 per-kernel validation reports. | Partial (fixes + CPU/static tests + reports; GPU compile/run pending L4) | Pending |
| **Phase 4** | Verify `CustomGDNModel` vs `Qwen35` on real checkpoint config/weights (CPU tiny/subset sanity check with reference slots only, clearly labeled), verify `Backbone` batch/seq reset contracts. | Partial (real Triton E2E pending L4) | Pending |
| **Phase 5** | Add `scripts/benchmark_extra_e2e.py` for the 3 extra prompt scenarios (keeping `gdnbench/settings.py` untouched); update static memory analysis; leave production kernel launch defaults untouched until L4 profiling runs. | Partial (measured A/B & L4 tuning pending L4) | Pending |
| **Phase 6** | Execute readiness-gated official validation/benchmark/memory/extra-E2E scripts; refresh JSON evidence (honestly `PENDING` where GPU-blocked). | Blocked on authorized L4 | Pending |
| **Phase 7** | Write all `reports/*.md` final submission documents, run full CPU test suite + `py_compile` + `git diff --check`, report exact completion & next actions for user. | Yes | Pending |
