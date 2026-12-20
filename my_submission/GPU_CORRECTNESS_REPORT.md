# GPU Kernel Correctness Report

**Status: PENDING — no GPU kernel was executed.**

## Environment and evidence

The local preflight was run on 2026-12-20:

```powershell
python scripts/l4_preflight.py
```

It exited with code 2 (`BLOCKED`). The refreshed machine-readable result is
[`reports/l4_environment.json`](reports/l4_environment.json).

| Component | Observed |
|---|---|
| Python | 3.13.1 on Windows 11 |
| PyTorch | 2.7.0+cpu; `torch.cuda.is_available()` is false |
| Triton | Not installed |
| CUDA toolkit | `nvcc` not found |
| Driver-visible GPU | NVIDIA GeForce RTX 3050 A Laptop GPU, 4094 MiB, driver 592.82; not an L4 |
| Qwen3.5-0.8B checkpoint | Config and indexed shard available locally |
| CUDA/Triton smoke test | `SKIPPED` because CUDA is unavailable |

The Modal image is configured in `modal_eval.py` for Python 3.12, CUDA 12.8,
PyTorch 2.5.1, Triton 3.1.0, and an L4. This is configuration, not evidence of
a provisioned or executed remote environment. The authorized command
`modal run my_submission/modal_eval.py --mode preflight` built the image and
installed the pinned packages, but Modal rejected the L4 function before
execution with `Please add a payment method to use L4 GPU functions.` No GPU
was allocated, and no Modal L4 function ran. The smoke test and kernel
validation remain unexecuted.

## Kernel results

| Kernel | Official GPU cases | Result |
|---|---:|---|
| `conv1d_prefill` | 0 | PENDING |
| `conv1d_decode` | 0 | PENDING |
| `gdn_prefill` | 0 | PENDING |
| `gdn_decode` | 0 | PENDING |
| `gated_rmsnorm` | 0 | PENDING |

The official validator was attempted:

```powershell
python scripts/validate_l4_kernels.py
```

It exited with code 2 before importing or running the kernels. The generated
[`reports/l4_kernel_validation.json`](reports/l4_kernel_validation.json)
records `PENDING`, zero kernels and zero cases. No numerical tolerances were
changed, and no correctness pass is claimed. Consequently, supported GPU
shapes, dtypes, boundary behavior, finite outputs, return shape/dtype, input
immutability, and recurrent/convolution state updates remain unverified.

The CPU/mock regression suite ran:

```powershell
python -m unittest discover -s tests -v
```

Result: **47 tests run, 46 passed, 1 GPU-only test skipped**. The skipped test
requires CUDA and Triton; CPU/mock results do not establish GPU correctness.

## Next validation

After an authorized Modal L4 run reports `READY` and a passing Triton CUDA
smoke test, run:

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
```

The validation report must show all five kernels and all configured check,
benchmark, and recorded-real-activation cases passing before any performance
result is considered valid.
