# Reproduction Guide (Phase 7 Submission Package)

**Project:** GDN-Model (`Bhupendra-glitch/GDN-model`)  
**Target:** NVIDIA L4 24GB (SM 8.9)  
**Model:** Qwen3.5-0.8B  
**Date:** 2026-12-25

This guide uses commands that exist in this repository. Do not treat this document as evidence that NVIDIA L4 validation or benchmarking has already passed; target-GPU execution is currently blocked/pending in recorded reports.

## 1. Environment requirements

### Hardware / runtime
- NVIDIA GPU required for Triton kernel execution and official benchmarking. **Target:** NVIDIA L4 24GB.
- CUDA-capable NVIDIA driver compatible with the installed PyTorch CUDA build.
- For Modal path: Modal account with billing/payment method configured and explicit approval for paid L4 usage (not used in this Phase 7 packaging step).

### Software
- Python 3.12 recommended for the Modal/L4 image; local repo has been used with Python 3.13 for CPU/static checks.
- CUDA-enabled PyTorch (must report `torch.cuda.is_available() == True` on target machine).
- Triton compatible with the PyTorch/CUDA build.
- `safetensors`, `huggingface_hub`.
- CUDA toolkit / `nvcc` only needed for CUDA C++ extension work (not required for the existing Triton submission path).

### Model checkpoint
- `Qwen/Qwen3.5-0.8B` (Hugging Face) or a local copy.
- Loader checks `GDN_MODEL_PATH` first, then the default Hugging Face cache.

## 2. Repository setup

```bash
git clone https://github.com/Bhupendra-glitch/GDN-model.git
cd GDN-model
```

Create/activate a virtual environment (example):

```bash
# Linux/macOS
python3.12 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install a CUDA-enabled PyTorch build appropriate for your driver/GPU first (see https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Dependency / runtime verification

```bash
python -c "import torch, triton; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(triton.__version__)"
```

Expected for target run: CUDA available, Triton import succeeds, GPU is NVIDIA L4.

## 4. Model checkpoint setup

```bash
huggingface-cli download Qwen/Qwen3.5-0.8B
```

Optional local path:

```bash
# Linux/macOS
export GDN_MODEL_PATH=/path/to/Qwen3.5-0.8B

# Windows PowerShell
$env:GDN_MODEL_PATH = "D:\models\Qwen3.5-0.8B"
```

## 5. Preflight (required before GPU claims)

```bash
python scripts/l4_preflight.py
```

Proceed only when preflight reports `READY` and the intended NVIDIA L4 is detected. Current recorded local result is `BLOCKED` (CPU-only PyTorch, no Triton, no nvcc, RTX 3050 detected).

## 6. CPU/static/local checks (no GPU required)

```bash
# Full CPU-compatible test suite (GPU tests skip when CUDA/Triton unavailable)
python -B -m unittest discover -s tests -v

# Syntax/compile check (selected files)
python -B -m py_compile my_submission/solution.py my_submission/custom_gdn_prefill.py scripts/l4_preflight.py scripts/validate_l4_kernels.py scripts/validate_backbone_e2e.py

# Static GDN prefill tensor-lifetime estimate (NOT measured VRAM)
python scripts/analyze_gpu_memory.py --batch 1 --sequence 4096 --heads 16 --head-dim 128 --dtype bf16
```

## 7. GPU kernel correctness (target L4)

```bash
python scripts/validate_l4_kernels.py
```

Runs official-shape/tolerance-oriented kernel validation. Do not claim pass without a real CUDA/Triton GPU run and recorded report.

## 8. End-to-end validation (target L4)

```bash
# Submission-owned validation runner
python scripts/validate_backbone_e2e.py

# Official evaluator E2E-only (development check)
python evaluate.py my_submission --e2e-only --quick
```

Correctness gate (from evaluator): tie-aware top-1 agreement >= 0.98 and mean KL <= 1e-2 on development batches; logits must be finite.

## 9. Benchmark commands (target L4, after correctness passes)

```bash
# Kernel benchmark runner
python scripts/benchmark_l4_kernels.py

# GDN prefill memory-lifetime A/B (correctness-gated)
python scripts/benchmark_gdn_memory_lifetime.py

# Official evaluator (quick)
python evaluate.py my_submission --quick

# Official evaluator (full / non-quick for final results)
python evaluate.py --baseline --out my_submission/baseline_l4.json
python evaluate.py my_submission --out my_submission/score_l4.json
```

Optional profiling/tuning (only after correctness passes):

```bash
python scripts/profile_triton_kernels.py
python scripts/autotune_kernels.py
python scripts/optimize_gdn_memory.py
```

## 10. Modal NVIDIA L4 workflow (optional; requires explicit paid authorization)

Configured in `my_submission/modal_eval.py` (CUDA 12.8 devel image, Python 3.12, torch==2.5.1, triton==3.1.0, L4 GPU, persistent HF cache volume `gdn-qwen35-08b-cache`). **Do not run until billing/payment method is configured and paid L4 usage is explicitly approved.**

```bash
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode e2e-validate
modal run my_submission/modal_eval.py --mode benchmark
modal run my_submission/modal_eval.py --mode memory
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json
```

## 11. Result collection / expected outputs

Machine-readable reports are written under `my_submission/reports/` by the project scripts (names used by existing tooling include):

- `l4_environment.json`
- `l4_kernel_validation.json`
- `backbone_e2e_correctness.json`
- `l4_kernel_benchmark.json`
- `gdn_prefill_memory_lifetime.json`
- `gpu_memory_analysis.json` / optimization/profile/autotune JSONs (when run)

Evaluator outputs:

- `my_submission/score.json` (default evaluate.py output location behavior depends on args)
- `my_submission/score_l4.json` (recommended explicit output for L4 full run)

Expected output format: JSON with correctness/timing fields; E2E correctness includes top-1 agreement and KL metrics; kernel checks include per-case tolerances/errors.

## 12. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `ModuleNotFoundError: No module named 'triton'` | Triton not installed / CPU-only env | Install compatible Triton in CUDA env; run preflight. |
| `torch.cuda.is_available() == False` | CPU-only PyTorch or driver/CUDA mismatch | Install CUDA-enabled PyTorch matching GPU/driver. |
| Preflight `BLOCKED` | Missing CUDA/Triton/L4/model | Fix reported blockers; do not claim readiness. |
| Modal rejects before run (`payment method`) | Modal billing not configured | Configure billing and get explicit approval before retrying. |
| `validate_*` exits code 2 with PENDING | Readiness gate failed | Check `my_submission/reports/l4_environment.json` and resolve blockers. |
| E2E fails top-1/KL | Kernel/state/cache mismatch | Re-run kernel validation, inspect failing batch/position diagnostics, fix before benchmarking. |
| OOM on large scenario | GPU memory limit / fragmentation | Confirm L4 24GB, reduce debug load, measure peak allocated/reserved; do not guess. |

## 13. Evidence rule

Only report NVIDIA L4 correctness/performance/memory improvements when backed by actual L4 run artifacts (JSON reports / evaluator score files) produced on an L4 machine. Keep historical RTX 3050 and static-analysis results labeled as non-L4 / non-measured.
