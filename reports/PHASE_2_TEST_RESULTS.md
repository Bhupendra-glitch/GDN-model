# Phase 2 Test Results

## Status

Local CPU and source-level validation completed. GPU validation is **BLOCKED**,
not passed or inferred.

## Environment

- OS: Windows
- Python: 3.13.1
- PyTorch: 2.7.0+cpu
- CUDA available: no
- CUDA runtime version: none
- CUDA device count: 0
- Triton installed: no

The five Triton kernels were not compiled or executed. No Modal job or paid GPU
compute was requested.

## Tests executed

| Command/check | Result |
|---|---|
| `python -m unittest discover -s tests -p test_kernel_wrapper_contracts_cpu.py -v` | **2 passed**. CPU fallback and invalid-shape regression cases. |
| `python -m unittest discover -s tests -v` | **71 run: 63 passed, 8 skipped, 0 failed**. |
| AST parsing of the five kernel files and two modified test files | **Passed** (7 files). |
| `git diff --check` | **Passed**. |
| `python -m compileall -q -f my_submission\kernels tests` | **Tooling failure**: Python could not find temporary `.pyc` files under `__pycache__` on Windows. This did not affect the unittest run; AST parsing passed. |

## CPU / mock / GPU breakdown

- **CPU/reference fallback:** the two new CPU wrapper tests passed. They verify
  non-contiguous CPU inputs against the canonical reference for all five
  wrappers, including state updates, and verify invalid dimensions raise
  `ValueError` before dispatch.
- **Import-only Triton stub:** when Triton is absent, the CPU test module uses a
  minimal JIT decorator stub solely to import the wrappers. Inputs stay on CPU,
  so the wrapper returns the reference implementation and no kernel is invoked.
  This is not a mock substitute for GPU testing.
- **Existing CPU/mock suite:** the other available unit tests passed as part of
  the 63 passing tests.
- **GPU-only:** 8 tests were skipped because CUDA and Triton are unavailable:
  seven GPU kernel-contract tests (including the new unsupported-GDN-dtype
  fallback case) and one GDN scratch-lifetime integration test. They are not
  counted as passed.

## Test coverage added

- `tests/test_kernel_wrapper_contracts_cpu.py`: CPU fallback parity for all five
  wrappers using non-contiguous inputs, convolution/GDN state updates, and
  invalid-shape rejection.
- `tests/test_kernel_contracts_gpu.py`: CUDA-only reference checks for the GDN
  float64 reference fallback. This remains skipped on this host.

## Limitations

CPU fallback verifies wrapper validation and reference dispatch; it does not
compile Triton, verify the GPU fast paths, establish GPU numerical parity, or
measure speed. L4-specific validation remains pending.
