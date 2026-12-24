# Remaining Issues & Blockers

**Generated:** 2026-12-24 (UTC)  
**Submission Readiness:** **NOT READY**

---

## 1. Critical Blockers (Preventing Submission Readiness)

1. **No Authorized NVIDIA L4 Execution Environment:**
   - Local host runs Windows 11 / Python 3.13.1 with `torch 2.7.0+cpu`, no `triton`, no `nvcc`, and only an RTX 3050 A Laptop GPU (4094 MiB, not L4).
   - Modal L4 runner (`my_submission/modal_eval.py`) previously failed before GPU allocation with `Please add a payment method to use L4 GPU functions.`
   - No paid Modal job was launched in this session.
2. **Zero L4 Kernel Correctness Executions:** All 5 Triton kernels remain `PENDING` on L4 (including the 2026-12-24 safety fixes G1, G2, D1, R3, CP3, CD2, CD3).
3. **Zero L4 End-to-End Validations:** `0/14` dev batches tested on L4 (`top-1 >= 0.98`, `mean KL <= 1e-2` unverified with Triton kernels).
4. **Zero L4 Official Benchmarks or Memory A/B Measurements:** Neither the 4 official E2E scenarios, the 3 supplemental E2E scenarios, the 5 kernel benchmark categories, nor the `gdn_prefill` scratch-lifetime A/B have been measured on L4.
5. **Missing Challenge Documentation Deliverables (`GDN_Kernel_Challenge.pdf` §7):**
   - `docs/conv1d_prefill.pdf` (1 page max)
   - `docs/conv1d_decode.pdf` (1 page max)
   - `docs/gdn_prefill.pdf` (1 page max)
   - `docs/gdn_decode.pdf` (1 page max)
   - `docs/gated_rmsnorm.pdf` (1 page max)
   - `docs/backbone.pdf` (1 page max, if submitting `Backbone`)
   - Final presentation slides
   - Without its one-page PDF, an optimized kernel is scored as baseline.

---

## 2. Technical Risks Requiring First-Run L4 Verification

| ID | Risk | Location | Verification Mechanism |
|---|---|---|---|
| **CP1 / CD1** | `torch.uint16` / `torch.uint64` pointer views and `bitcast=True` were verified on PyTorch 2.7.1 + Triton 3.3.1 (RTX 3050), **not** on Modal's pinned PyTorch 2.5.1 + Triton 3.1.0. | `conv1d_prefill.py`, `conv1d_decode.py` | Enhanced `_cuda_triton_smoke_test()` in `scripts/l4_pipeline.py` tests `bf16_uint64_bitcast` during preflight. |
| **G3** | Historical `gdn_prefill` `real activations #2` had `max_rel = 1.32e-2` vs `3.0e-2` (2.27× margin, slightly below the PDF's 3× target). | `gdn_prefill.py` | Re-measure on L4 across official cases + dev/stress sets. |
| **G5** | FP16 intermediates (`Tinv`, `u`, `w`, `h`, `vn`) may overflow on large magnitudes (FP16 max 65504). | `gdn_prefill.py` | Covered by `tests/test_kernel_contracts_gpu.py`. |
| **G7** | `int32` element offsets in `conv1d_prefill`, `conv1d_decode`, `gdn_prefill` reach 1.61B at `B=64, T=4096, C=6144` (safe `< 2.147B`, risky beyond spec). | `conv1d_*.py`, `gdn_prefill.py` | Monitor if scaling beyond challenge limits. |
| **CFG1** | `modal_eval.py` uses `nvidia/cuda:12.8.0-devel-ubuntu22.04` with `torch==2.5.1` (default PyPI wheel targets cu124). Runtime L4 test pending. | `my_submission/modal_eval.py` | Verified on first authorized `--mode preflight` run. |
| **DOC1** | `gdnbench/settings.py` defines 4 official E2E scenarios; prompt lists 5. | `gdnbench/settings.py` vs `scripts/benchmark_extra_e2e.py` | Resolved cleanly without modifying `gdnbench/settings.py`. |
| **PERF1** | `CustomGDNModel` only replaces residual tensor allocations (`h.add_(x)`); it does not yet fuse projections, RMSNorm, RoPE, MLP, or capture decode CUDA graphs (major upside for the 40-point E2E score). | `my_submission/custom_gdn_prefill.py` | Phase 5 optimization after correctness passes on L4. |
| **DATA1** | Hidden challenge test set is not present locally. | N/A | Organizers evaluate on hidden set (`B <= 64, T <= 4096, decode <= 256`). |
