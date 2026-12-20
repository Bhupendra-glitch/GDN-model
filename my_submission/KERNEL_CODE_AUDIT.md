# Triton Kernel Code Audit

## Scope and evidence

Reviewed all five files in `my_submission/kernels/`, the submission wrappers, `CustomGDNModel`, official reference and evaluator kernel checks/tolerances, benchmark shapes, cache/model flow, current profiling/autotuning helpers, tests, and saved machine-readable reports.

This is a static code audit plus CPU-side tests. It is **not** evidence that the Triton kernels compile, run correctly, or perform well on an L4. NVIDIA-SMI detects an RTX 3050 A Laptop GPU, but PyTorch is CPU-only, `nvcc` and Triton are unavailable, and no L4 is present. The missing model shard has been downloaded and all 488 tensors were read on CPU. No Modal job or GPU measurement was performed.

## Findings

### Fixed

1. **Profiler metadata used the wrong dimension for `gated_rmsnorm` (medium, tooling only).** The normalization output’s hidden width is `LayerParams.D`; `LayerParams.C` is the convolution channel width. The profiler was reporting `next_power_of_2(C)` as `BLOCK_D`, although the kernel wrapper derives the launch width from the actual normalization input. This did not alter kernel launches, but could mislead candidate/profile interpretation. The metadata now uses `params.D`, with a regression test that deliberately distinguishes `D` and `C`.
2. **`gdn_prefill` launch-count documentation was stale (low).** The wrapper performs six Triton launches (prep, KKT, triangular solve, UW, forward-H, forward-O), while its pipeline header said five. The comment now states six.
3. **Modal checkpoint readiness accepted a partial shard set (medium, provisioning).** The runner previously skipped download when `config.json` and any one safetensors file existed, even if the model index referenced additional missing shards. It now reuses the shared checkpoint inspector, retries the download for incomplete checkpoints, and raises a clear error if the checkpoint is still incomplete. CPU regression tests cover complete and missing indexed shards.

### No confirmed kernel defect from static review

The reviewed address calculations and state contracts appear consistent with the official references for evaluator-supported inputs: causal conv uses left-zero padding; decode updates convolution and recurrent state in place; RMSNorm reduces in fp32 with a tail mask; GDN prefill handles sequence tails through `T_pad`; and GDN decode tiles disjoint state columns. This is a static assessment only; it does not establish numerical parity.

## Per-kernel assessment

| Kernel | Static assessment | Main validation focus |
|---|---|---|
| `gdn_prefill` | Layout and recurrence structure match the chunked reference; fixed `CHUNK=64`, `BLOCK_V=32`, bf16 intermediates, and tail behavior need actual device validation. The wrapper allocates several full-size scratch tensors, so peak memory should be measured on L4. | Odd lengths, partial final chunks, final fp32 state, finite values, and the official output/state tolerances. |
| `gdn_decode` | Each program updates a distinct value-column tile in the fp32 recurrent state; the launch has no inter-program read/write dependency. Correctness is still unverified for sequential repeated calls. | State and output tolerance over repeated decode, batch shapes, and finite state. |
| `gated_rmsnorm` | fp32 sum/reduction, power-of-two padding, and column masking are structurally sound for odd hidden widths. The evaluator’s production dimension is expected to be power-of-two. | Odd D, tail rows, output dtype/shape, and official tolerance. |
| `conv1d_prefill` | The K=4 fast path’s register window implements causal ordering and masks history before sequence start; state is packed from the final four input values with zero padding for short sequences. The generic reference fallback is retained. | T smaller than K, odd lengths, exact returned state, alignment fallback, and output tolerance. |
| `conv1d_decode` | K=4 packed shift/append and output use the pre-update state plus new token; generic path shifts state in place. | Exact state mutation across multiple calls, batch branches, and non-K=4 fallback. |

## Integration review

`CustomGDNModel` retains the reference model’s attention path and directs linear-attention layers through the five submission slots. Prefill initializes convolution and SSM caches; decode reuses and updates them. `SlotBackbone.prefill` clears/replaces its prior cache; attention K/V buffers are initialized in the reference cache constructor and populated by the reference attention implementation. CPU mock/unit coverage exercises these interfaces, but full-model numerical agreement on actual weights remains unverified.

The existing E2E and kernel JSON reports are `PENDING`, with zero GPU cases executed. They are correctly not treated as validation results.

## Performance review

No launch-parameter or arithmetic changes were made to production kernels: there are no measured L4 profiles to support such a change. The existing tuner is report-only and must not be used to change defaults until every candidate passes official checks and an L4 timing comparison is available. `gdn_prefill` scratch allocation and launch count are candidates for measurement, not asserted bottlenecks.

## Local verification

`python -m unittest discover -s tests -v` ran **52 tests: 51 passed, 1 GPU-only test skipped**. `git diff --check` passed. These checks cover CPU/mock infrastructure, the profiler metadata regression, checkpoint completeness, and a source-level guard that padded GDN Q/K rows remain zero-initialized. They do not compile or execute Triton kernels.

## Priorities

- **Critical:** none confirmed statically.
- **Medium:** GPU correctness is unverified for every kernel; this is an execution blocker, not a confirmed kernel bug. The profiler metadata issue above is fixed.
- **Low:** stale GDN prefill launch-count documentation fixed. Static shape assumptions (including `D` divisibility by `BLOCK_V` and power-of-two Triton ranges) should remain explicit if supporting dimensions beyond the official model is ever required.

## Next validation commands

On a compatible CUDA/Triton environment with the complete model weights:

```powershell
python scripts/validate_l4_kernels.py
python scripts/validate_backbone_e2e.py
python scripts/profile_triton_kernels.py
python scripts/autotune_kernels.py
```

Run on an authorized NVIDIA L4 for target-specific results. These commands were not run against a GPU during this audit.
