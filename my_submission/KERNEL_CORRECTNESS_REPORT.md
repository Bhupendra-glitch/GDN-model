# Kernel Correctness Report

## Result

**GPU correctness: PENDING — no Triton kernel execution occurred during this audit.**

The saved preflight report records:

- PyTorch `2.7.0+cpu`; CUDA build unavailable. NVIDIA-SMI detects an RTX 3050 A Laptop GPU (4094 MiB), not an L4; `nvcc` is unavailable.
- Triton is not installed.
- The missing `model.safetensors-00001-of-00001.safetensors` shard has now been downloaded; all 488 tensors were read successfully on CPU.

Therefore, no real kernel correctness case, L4 performance measurement, or full-weight Backbone E2E case is claimed. Existing validation and profiling reports remain pending and contain no measured GPU results.

## Kernel-by-kernel status

| Kernel | Static audit | Official GPU correctness |
|---|---|---|
| `gdn_prefill` | Reviewed chunk recurrence, zero-padded tail staging, final state writes, and output layout. No proven defect found statically. | PENDING |
| `gdn_decode` | Reviewed fp32 state update, tile independence, and output layout. No proven defect found statically. | PENDING |
| `gated_rmsnorm` | Reviewed fp32 RMS accumulation and non-power-of-two masking. No proven defect found statically. | PENDING |
| `conv1d_prefill` | Reviewed causal K=4 window, short-sequence padding, packed state, and fallback. No proven defect found statically. | PENDING |
| `conv1d_decode` | Reviewed K=4 state shift/append, batch tiling, and generic fallback. No proven defect found statically. | PENDING |

“No proven defect found statically” does not mean tested or passed.

## Changes and tests

The audit corrected the profiler’s `gated_rmsnorm` metadata to report the normalization dimension rather than the convolution width, and added a regression test. The `gdn_prefill` module header was also corrected from five launches to six. This pass adds a source-level regression check that padded Q/K rows are zero-masked and stored for the full chunk, matching the existing implementation. No kernel math, public signatures, evaluator code, or numerical tolerances were changed.

The current CPU-compatible suite ran **52 tests: 51 passed, 1 GPU-only test skipped**. This includes synthetic CPU model/reference and cache tests plus profiling/report infrastructure tests; none substitutes for the official CUDA kernel checks.

Run CPU-compatible tests from the repository root:

```powershell
python -m unittest discover -s tests -v
git diff --check
```

For GPU validation after provisioning CUDA-enabled PyTorch, compatible Triton, and the complete checkpoint:

```powershell
python scripts/validate_l4_kernels.py
python scripts/validate_backbone_e2e.py
python scripts/profile_triton_kernels.py
python scripts/autotune_kernels.py
```

Use the official evaluator’s configured tolerances unchanged. No Modal GPU jobs were launched.
