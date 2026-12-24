# Phase 3 Backbone Integration

## Status

**Local integration and CPU validation complete; full-checkpoint execution and
GPU validation remain pending.** The custom backbone was exercised with a
small synthetic model and the real submission loader. No 14-batch GPU pass,
Triton execution, or L4 result is claimed.

## Existing architecture

- `gdnbench.config.load_dims` reads the Qwen3.5 text-model config and creates
  immutable `Dims`.
- `gdnbench.weights.load_weights` reads safetensors, strips
  `model.language_model.`, casts tensors to the requested dtype/device, and
  excludes the checkpoint's unused vision/MTP parameters.
- `gdnbench.model.Qwen35` maps those names into embeddings, 24 transformer
  layers, attention/GDN parameters, norms, and a tied embedding/LM head.
- `gdnbench.backbone.SlotBackbone` creates a fresh cache on prefill, calls the
  model, and uses one-token decode calls against that cache.
- `my_submission.solution.Backbone` inherits that interface but uses
  `CustomGDNModel`. Its five slots preserve the public kernel APIs.
- `CustomGDNModel` keeps the reference layer math, uses in-place residual
  accumulation, and routes linear-attention layers through the conv/GDN/norm
  slots. Full-attention layers and MLPs remain the `Qwen35` PyTorch code.

## Model configuration and weight mapping

The cached checkpoint is `Qwen/Qwen3.5-0.8B`. Its config reports 24 layers
(18 linear-attention/GDN and 6 full-attention), hidden size 1024, vocabulary
248,320, 16 GDN heads with 128-dimensional key/value heads, and convolution
width 4. `load_dims` was run against that config successfully.

Safetensors metadata inspection found 320 text-model parameters. All expected
names and shapes match `_expected_weight_shapes` and the `Qwen35` constructor;
the mapping was also used to initialize a meta-device model and verify all 24
layer mappings without allocating parameter storage. The checkpoint's GDN
normalization weight has shape `[Dv]` per head; the model reshapes GDN output to
`[B*T*H,Dv]` before applying it.

Full checkpoint tensor loading was **not** attempted in this session. The host
had about 1.05 GiB free RAM, below the approximate memory needed to materialize
the full model weights. Thus the checkpoint's tensor values and actual
full-checkpoint forward pass were not revalidated here.

Changes made:

- Config parsing now reports missing fields, invalid layer types/counts,
  incompatible GDN head dimensions, invalid RoPE values, and unsupported
  attention-head relationships with explicit errors instead of relying on an
  assertion or later tensor failures.
- Model initialization validates exact required/missing/unexpected parameter
  names, shapes, floating dtypes, device placement, and projection dtype
  consistency before binding layers.
- Weight loading reports absent shards, empty text-model weights, duplicate
  text-model keys, and unavailable requested CUDA devices.
- `from_pretrained` validates configuration before materializing weights.

## Prefill, decode, residuals, and cache

- A new prefill allocates a new cache. Attention K/V storage is zeroed to
  `[B,kvH,max_len,head_dim]`; convolution and fp32 SSM state are populated by
  each GDN prefill slot.
- Decode passes the new projected token through in-place convolution-state
  update, then in-place GDN-state update, followed by gated RMSNorm and output
  projection. Attention K/V writes use the current cache position.
- Cache batch, length, and capacity are validated. Invalid rank/dtype/device,
  batch mismatch, multi-token decode, missing cache, and capacity overflow now
  produce actionable exceptions rather than assertions or incidental errors.
- The custom model uses the same forward-input validation as `Qwen35`. Its
  in-place residual addition remains numerically identical to the reference in
  the synthetic CPU integration tests.
- `gdnbench.slots.load_submission` now removes its temporary submission path
  from `sys.path` even if module execution fails.
- `solution.py` imports Triton kernels lazily for CUDA inputs and routes CPU
  inputs to canonical reference functions. This permits CPU integration tests
  without importing Triton and does not emulate GPU execution.

## Reference parity evidence

`tests/test_custom_gdn_prefill.py` exercised a synthetic two-layer
GDN+attention model on CPU with canonical reference slots:

- Custom `CustomGDNModel` and `Qwen35` logits matched exactly during prefill.
- Convolution and fp32 recurrent state matched after prefill and three repeated
  decode steps; attention K/V caches and cache lengths also matched.
- Public `solution.py` loading via `load_submission` produced a `Backbone` that
  matched reference prefill/decode logits and state. The test also changed
  batch size across prefills and verified the cache was replaced.
- Logits were checked for finiteness.

These are **synthetic CPU/reference-slot integration results**, not execution
with the real checkpoint or Triton GPU slots.

## Development validation pipeline

The official test set remains `data/dev_test_set.json`, with 14 batches. A CPU
structural test checks each prompt/continuation shape against
`gdnbench.settings.E2E_LIMITS`; the test passed. The existing E2E validator and
official thresholds were preserved:

- Tie-aware top-1 agreement: at least `0.98`.
- Mean KL(base || custom): at most `1e-2`.
- Finite logits and cache/state checks are required.

The readiness-gated E2E validator was run locally and refreshed
`my_submission/reports/backbone_e2e_correctness.json`: 14 expected, 0 tested,
0 passed, 0 failed, status `PENDING`. It exited 2 because PyTorch is CPU-only
and Triton is absent.

## Known limitations

- No full checkpoint tensor load or real-checkpoint forward was run in this
  session because of memory limits.
- The real 14-batch set has not been executed: **0/14**.
- All 8 GPU-only tests remain skipped; no Triton compilation, kernel parity,
  L4 correctness, or performance result exists.
- Model validation intentionally targets this harness's Qwen3.5 architecture,
  including equal GDN key/value head dimensions and the exact known text-model
  weight map. An alternative checkpoint architecture must fail validation
  clearly rather than be partially consumed.
