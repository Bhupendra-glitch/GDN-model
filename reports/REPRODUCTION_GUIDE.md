# Reproduction Guide

**Generated:** 2026-12-24 (UTC)

---

## 1. Local CPU Verification (No GPU / No Cost)

Run all CPU-compatible static safety, reference-math, mock-E2E, profiling-harness, memory-model, and preflight tests:

```powershell
# Full unit test suite (GPU-only tests skip cleanly when CUDA/Triton are absent)
python -B -m unittest discover -s tests -v

# Syntax compilation check
python -B -m py_compile my_submission/kernels/gdn_prefill.py my_submission/kernels/gdn_decode.py my_submission/kernels/gated_rmsnorm.py my_submission/kernels/conv1d_prefill.py my_submission/kernels/conv1d_decode.py scripts/l4_pipeline.py scripts/benchmark_extra_e2e.py tests/test_static_kernel_safety.py tests/test_kernel_contracts_gpu.py

# Environment preflight check (exits 2 if CUDA/Triton/L4 unavailable)
python scripts/l4_preflight.py

# Static GDN prefill tensor-lifetime estimates (NOT measured VRAM)
python scripts/analyze_gpu_memory.py --batch 8 --sequence 4096 --heads 16 --head-dim 128 --dtype bf16
```

---

## 2. Authorized NVIDIA L4 Environment Setup

### Option A: Modal (`my_submission/modal_eval.py`)

`my_submission/modal_eval.py` pins:
- Base image: `nvidia/cuda:12.8.0-devel-ubuntu22.04`
- Python: `3.12`
- Packages: `torch==2.5.1`, `triton==3.1.0`, `safetensors`, `huggingface_hub`
- GPU: `L4` (24 GB VRAM)
- Persistent HF cache volume: `gdn-qwen35-08b-cache`

> **Billing note:** Do not run `modal run` until a payment method is configured in Modal and paid L4 usage is explicitly authorized.

```powershell
# 1. Preflight (includes fp32 add_one AND bf16+uint64+bitcast Triton smoke tests)
modal run my_submission/modal_eval.py --mode preflight

# 2. Official kernel correctness (all 5 kernels)
modal run my_submission/modal_eval.py --mode validate

# 3. Official E2E backbone validation (14 dev batches)
modal run my_submission/modal_eval.py --mode e2e-validate

# 4. Official kernel benchmarks (correctness-gated)
modal run my_submission/modal_eval.py --mode benchmark

# 5. GDN prefill scratch-lifetime memory A/B (correctness-gated)
modal run my_submission/modal_eval.py --mode memory

# 6. Full official evaluator score (non-quick for final submission)
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json

# 7. Slot breakdown inside SlotBackbone
modal run my_submission/modal_eval.py --mode profile --submission baseline
modal run my_submission/modal_eval.py --mode profile --submission my_submission
```

### Option B: Direct Linux NVIDIA L4 Host

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 triton==3.1.0 safetensors huggingface_hub
huggingface-cli download Qwen/Qwen3.5-0.8B   # or: export GDN_MODEL_PATH=/path/to/Qwen3.5-0.8B

# 1. Preflight (must exit 0 with status == READY and NVIDIA L4 detected)
python scripts/l4_preflight.py

# 2. Kernel correctness + comprehensive GPU contract test suite
python scripts/validate_l4_kernels.py
python -B -m unittest tests/test_kernel_contracts_gpu.py -v
python -B -m unittest tests/test_gdn_prefill_memory_lifetime.py -v

# 3. E2E development validation (14 batches; require top-1 >= 0.98, mean KL <= 1e-2)
python scripts/validate_backbone_e2e.py

# 4. Memory A/B and tuning (only after correctness passes)
python scripts/benchmark_gdn_memory_lifetime.py
python scripts/profile_triton_kernels.py
python scripts/autotune_kernels.py
python scripts/optimize_gdn_memory.py

# 5. Official full evaluation + supplemental 3-scenario benchmark
python evaluate.py --baseline --out my_submission/baseline_l4.json
python evaluate.py my_submission --out my_submission/score_l4.json
python scripts/benchmark_extra_e2e.py --out my_submission/reports/extra_e2e_benchmark.json
```

---

## 3. Verification Acceptance Gates

- `l4_environment.json`: `"status": "READY"`, `"target_gpu_match": true`, `"cuda_triton_smoke_test": {"status": "PASS"}`
- `l4_kernel_validation.json`: `"status": "PASS"`, all 5 kernels pass every `CHECK_SHAPES`, `BENCH_SHAPES`, and real-activation case
- `backbone_e2e_correctness.json`: `"status": "PASS"`, `batches_tested == 14`, `top1_agreement >= 0.98`, `mean_kl <= 1e-2`, `cache_validation.status == "PASS"`
- `score_l4.json`: all 5 kernels `passed == true`, E2E `correctness.passed == true`, full (non-`--quick`) timing recorded
- `gdn_prefill_memory_lifetime.json`: `"status": "COMPLETED"`, measured `peak_allocated_bytes` / `peak_reserved_bytes` delta recorded
- `docs/*.pdf` + final presentation completed from measured L4 data (per `GDN_Kernel_Challenge.pdf` §7)
