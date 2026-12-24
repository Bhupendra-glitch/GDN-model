# Phase 3 Remaining Issues

## Outstanding work

1. **Full checkpoint values have not been loaded or executed locally.** The
   cached checkpoint's config and safetensors key/shape metadata match the
   expected model mapping, but the host had about 1.05 GiB free RAM and could
   not safely materialize the full model.
2. **Official development E2E remains pending.** The current validator reports
   14 expected batches and 0 tested because PyTorch is CPU-only and Triton is
   absent.
3. **No GPU reference/custom parity is established.** Kernel output/state
   tolerances, real cache behavior under Triton, and the official E2E
   top-1/KL thresholds require execution.
4. **No target performance evidence exists.** The RTX 3050 is detected by
   `nvidia-smi`, but is not exposed through this CPU-only PyTorch runtime and is
   not the NVIDIA L4.

## Compatibility risks

- Model initialization now requires the exact expected text-model parameter
  set, shape map, common device, floating parameters, and consistent projection
  dtype. A future checkpoint adding text parameters or changing shapes will
  fail early as unexpected/mismatched instead of silently ignoring data; the
  mapping must then be deliberately reviewed and updated.
- This GDN slot architecture assumes equal key/value head counts and dimensions.
  Other configurations are rejected explicitly.
- CPU `solution.py` calls use the canonical PyTorch reference. They validate
  integration but do not exercise Triton fast paths.
- Projection dtype consistency is enforced to prevent delayed `F.linear`
  failures. Normalization/gate scalars may retain their source floating dtype
  because the model converts them during computation.

## GPU-only validation requirements

- Compile all five Triton kernels on the target supported CUDA/Triton toolchain.
- Execute the existing 8 GPU-only tests; none may be treated as passed while
  skipped.
- Compare prefill and repeated decode outputs, recurrent/convolution state, and
  cache mutation against the reference using official kernel tolerances.
- Run the full `data/dev_test_set.json` evaluation: all 14 batches, tie-aware
  top-1 at least `0.98`, mean KL no greater than `1e-2`, finite logits, and
  cache validation.
- Confirm the complete checkpoint loads at requested device/dtype and that no
  config/weight validation errors occur on the actual execution host.
- Only after correctness passes, profile end-to-end behavior on an authorized
  NVIDIA L4. No paid Modal job was launched in Phase 3.

## Recommended fixes / next actions

1. Provide an authorized CUDA-enabled PyTorch/Triton environment (preferably the
   target L4) with enough memory for the full checkpoint.
2. Run `python scripts/l4_preflight.py` and resolve environment blockers.
3. Run `python scripts/validate_l4_kernels.py`, then
   `python scripts/validate_backbone_e2e.py`. Preserve skipped/pending status
   until actual execution.
4. If checkpoint mapping fails, compare safetensors names/shapes and config
   values with `_expected_weight_shapes`; do not bypass strict missing or
   unexpected parameter checks.
5. After all 14 batches and cache checks pass, collect official L4 E2E and
   kernel measurements. Avoid performance changes or threshold changes before
   that evidence exists.
