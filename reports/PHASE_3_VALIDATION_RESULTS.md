# Phase 3 Validation Results

## Summary

Local validation passed for the synthetic CPU backbone path, configuration
validation, and cached-checkpoint metadata mapping. GPU validation is
**BLOCKED**, and the real-checkpoint E2E result is **PENDING**.

## Environment

- OS: Windows 11
- Python: 3.13.1
- PyTorch: 2.7.0+cpu
- `torch.cuda.is_available()`: false; CUDA device count: 0
- Triton: unavailable
- `nvidia-smi` sees an RTX 3050 A Laptop GPU, but the installed PyTorch is
  CPU-only and the device is not the target NVIDIA L4.
- The Qwen3.5 checkpoint config and safetensors shard are present locally.
- Free RAM at inspection was about 1.05 GiB; full model weights were not
  materialized.

## Tests executed

| Command | Result |
|---|---|
| `python -m unittest discover -s tests -p test_model_loading_contracts.py -v` | **4 passed**. Config validation, no-shard/CUDA guards, and cached-checkpoint metadata-to-model mapping. |
| `python -m unittest discover -s tests -p test_custom_gdn_prefill.py -v` | **3 passed**. Custom/reference prefill, repeated decode, state/cache, public loader, and invalid parameter/input checks. |
| `python -m unittest discover -s tests -v` | **76 run: 68 passed, 8 skipped, 0 failed**. |
| In-memory `compile()` of 10 changed Python files | **Passed**. |
| `git diff --check` | **Passed**. |
| `python scripts/validate_backbone_e2e.py` | Exit **2**, expected readiness block. Report refreshed with **14 expected, 0 tested**, CUDA/Triton blockers. |

## CPU, mock, and GPU separation

- **CPU/reference-slot integration:** passed for synthetic two-layer weights;
  reference and custom logits/state matched exactly across prefill and three
  decode calls. The production `solution.py` loader and CPU reference wrappers
  were exercised. This does not establish real-checkpoint or GPU parity.
- **CPU configuration/checkpoint metadata:** passed. The local config parsed;
  safetensors metadata exposed 320 text-model names/shapes, which matched the
  expected mapping and initialized a meta-device model. Weight values were not
  loaded.
- **CPU/mock validator tests:** passed as part of the full suite. Mock-backbone
  tests validate runner/cache logic only and are not model-correctness evidence.
- **Development inputs:** all 14 prompt/continuation batches passed structural
  checks against the official batch, prompt, and decode limits.
- **GPU-only:** 8 tests were skipped because CUDA and Triton are unavailable:
  seven kernel contract tests and one GDN scratch-lifetime GPU test. Skipped
  tests are not counted as passed.

## Official E2E batch progress

| Measure | Result |
|---|---:|
| Development batches expected | 14 |
| Batches executed against real reference/custom weights | 0 |
| Batches passed / failed | 0 / 0 |
| GPU execution status | PENDING |
| Blockers | CUDA-enabled PyTorch unavailable; Triton unavailable |

The refreshed machine-readable result is
`my_submission/reports/backbone_e2e_correctness.json`. Official correctness
thresholds in `gdnbench.settings` were not modified.

## Numerical results

- Synthetic CPU custom-backbone/reference comparison: exact equality for logits,
  convolution state, fp32 SSM state, and attention K/V cache after prefill and
  three decode steps; checked logits were finite.
- Real-checkpoint tensor loading and real model logits: **not run**.
- Real 14-batch tie-aware top-1/KL metrics: **not run**.
- GPU kernel numerical results: **not run**.

## Remaining L4 work

Run all skipped tests and `python scripts/validate_l4_kernels.py` in an
authorized CUDA/Triton environment, then run
`python scripts/validate_backbone_e2e.py` to execute all 14 development batches.
Only report Phase 3 GPU parity after real execution and successful official
threshold/cache checks. Benchmarking is a later step after correctness passes.
