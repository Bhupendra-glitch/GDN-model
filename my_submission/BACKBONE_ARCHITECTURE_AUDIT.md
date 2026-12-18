# Gated DeltaNet Custom Backbone Architecture Audit

## Scope and evidence

This audit is based on the handout's `gdnbench` source, the five current submission kernels, `solution.py`, `evaluate.py`, `CODEBASE.md`, `gdnbench/settings.py`, and `GDN_Kernel_Challenge.pdf`. It is a static source audit only: no kernel, model, profiler, local GPU, or Modal workload was run. Performance items below are hypotheses to profile, not measured results.

The checkpoint configuration is loaded at runtime by `gdnbench/config.py`. The model code dispatches from `dims.layer_types`; it does not hardcode the layer schedule. The challenge specification describes the Qwen3.5-0.8B text model as 24 layers (18 Gated DeltaNet and 6 full-attention layers), hidden size 1024, MLP size 3584, vocabulary 248,320, GDN heads 16 with key/value head dimensions 128, and causal convolution width 4 over 6144 channels.

## Current architecture

```text
input_ids [B,T]
  -> token embedding [B,T,hidden]
  -> repeat for each layer, in dims.layer_types order:
       residual = hidden
       x = input zero-centered RMSNorm
       x = GDN branch OR full-attention branch
       hidden = residual + x
       residual = hidden
       x = post-attention zero-centered RMSNorm
       x = down(silu(gate(x)) * up(x))
       hidden = residual + x
  -> final zero-centered RMSNorm
  -> tied embedding-weight LM projection
  -> logits
```

The current [solution.py](solution.py) supplies wrappers for the five submission kernels, then defines `Backbone` as a subclass of `gdnbench.backbone.SlotBackbone`. That class constructs `Qwen35` and delegates `prefill` and `decode` to its inherited pipeline. It is not yet a separate model execution implementation.

`SlotBackbone` resets/creates a cache for prefill, calls `Qwen35.forward`, and calls the same forward method with a one-token input for decode. The complete reference model is in [gdnbench/model.py](../gdnbench/model.py). The cache dataclass is in that file; there is no `gdnbench/cache.py`.

## Reference prefill execution

1. `SlotBackbone.prefill(input_ids, max_len)` discards the old cache and creates a new one. `Qwen35.new_cache` preallocates full-attention K/V for each attention layer as `[B, kv_heads, max_len, head_dim]`. GDN conv and recurrent states are created by the prefill kernels.
2. `Qwen35.forward` starts with `cache.length == 0`, embeds `[B,T]` token IDs, and computes RoPE sin/cos for positions `[0,T)`.
3. For each layer in the checkpoint's configured order:
   - Apply input zero-centered RMSNorm: `x / sqrt(mean(x^2)+eps) * (1 + weight)`, with FP32 intermediate arithmetic.
   - **Linear-attention/GDN branch:** independently project `qkv`, `z`, `b`, and `a`. Run causal `conv1d_prefill` on qkv, then `gdn_prefill`. The latter starts from a zero recurrent state and returns output `[B,T,H,Dv]` plus final FP32 state `[B,H,Dk,Dv]`. Apply gated RMSNorm to flattened token/head rows and project back to hidden size.
   - **Full-attention branch:** project query-plus-gate, key, and value; split query/gate; zero-center-normalize q/k; apply RoPE to the configured rotary prefix; write K/V into cache positions `[0,T)`; run SDPA with GQA and causal masking; sigmoid-gate the attention output and apply the output projection.
   - Add the attention/GDN result to the residual. Apply post-attention RMSNorm, the gate/up/down MLP, then its residual.
4. Apply final RMSNorm and the tied embedding-weight output projection. Ordinary prefill returns the final-position logits `[B,vocab]`. Increment `cache.length` by `T`.

## Reference decode execution

1. `SlotBackbone.decode(input_ids)` sends one token per batch row to `Qwen35.forward`. It reads `pos0 = cache.length`, requires `T == 1`, and checks `pos0 + 1 <= cache.max_len`.
2. Embed the token and compute RoPE for position `pos0`.
3. For each configured layer, perform input normalization and the same residual/MLP structure as prefill:
   - **GDN:** compute qkv/z/b/a projections for the token. `conv1d_decode` shifts `[B,C,K]` left and appends the new qkv token in place. `gdn_decode` decays and updates `[B,H,Dk,Dv]` FP32 state in place, then reads output from the updated state. Gated RMSNorm and output projection follow.
   - **Full attention:** compute q/gate/k/v, normalize q/k, apply RoPE at `pos0`, write the current K/V at that position, and attend over the cache prefix `[0,pos0+1)`. With one query token, the reference sets `is_causal=False`; future cache entries are outside the prefix.
4. Apply final RMSNorm and tied LM projection; increment cache length by one and return `[B,vocab]` logits.

## Persistent state and update rules

| State | Shape/layout | Dtype | Created/updated |
|---|---|---|---|
| Sequence position | scalar `Cache.length` | Python integer | Set to zero for a fresh prefill; incremented once per forward call by token count |
| GDN convolution state | `[B,C,K]`, channel-major tail | Input dtype (bf16 in challenge) | Prefill stores the last K inputs (zero-padded for short prompts); decode shifts left and appends current qkv |
| GDN recurrent state | `[B,H,Dk,Dv]`, indexed key then value | FP32 | Prefill starts at zero and returns the final chunk recurrence state; decode updates in place |
| Attention K cache | `[B,kv_heads,max_len,head_dim]` | Model dtype | Prefill/decode write at absolute positions; attention reads only the prefix through current position |
| Attention V cache | `[B,kv_heads,max_len,head_dim]` | Model dtype | Same position and prefix rules as K |

The one-step GDN rule in [gdnbench/reference.py](../gdnbench/reference.py) is: normalize q/k in FP32, scale q by `1/sqrt(D)`, compute `g = -exp(A_log)*softplus(a+dt_bias)` and `beta = sigmoid(b)`, then `S <- exp(g)S`, `S <- S + k*(beta*(v-S^T k))^T`, and `o <- S^T q`. The state is FP32 and updated in place during decode.

## Custom-kernel integration map

| Reference operation | Submission kernel | Input/output and state contract | Other work still done by PyTorch |
|---|---|---|---|
| Causal depthwise qkv convolution over prompt | [kernels/conv1d_prefill.py](kernels/conv1d_prefill.py) | qkv `[B,T,C]` plus weight `[C,K]` -> convolved qkv and conv tail `[B,C,K]`; K=4 bf16/aligned path uses packed 64-bit loads/stores, otherwise calls the reference | qkv projection |
| One-token causal convolution and tail shift | [kernels/conv1d_decode.py](kernels/conv1d_decode.py) | x `[B,C]`; updates conv state `[B,C,K]` in place and returns y; K=4 bf16/aligned path has batch-specific launch configurations and a generic fallback | qkv projection |
| Chunkwise Gated DeltaNet prompt recurrence | [kernels/gdn_prefill.py](kernels/gdn_prefill.py) | qkv/a/b and FP32 A_log/dt_bias -> bf16 output and FP32 final state | qkv/z/a/b projections |
| One-step Gated DeltaNet recurrence | [kernels/gdn_decode.py](kernels/gdn_decode.py) | qkv `[B,C]`, gates `[B,H]`; updates FP32 state `[B,H,D,D]` in place and returns output | qkv/z/a/b projections |
| Gated RMSNorm | [kernels/gated_rmsnorm.py](kernels/gated_rmsnorm.py) | x/z rows, FP32 weight, epsilon -> same-shaped/dtyped output; FP32 reduction and accumulation | flatten/reshape around the call |

The GDN prefill kernel uses six launches in source: preparation/layout, KKT construction, triangular inverse, u/w transforms, sequential chunk-state forward pass, and output pass. Its module header says “5 kernel launches” while enumerating six; this is a documentation inconsistency, not a basis for changing behavior.

## Operations still inherited from `SlotBackbone`

All model-level work currently remains in `Qwen35`: embedding, RoPE, zero-centered RMSNorm, every projection, attention SDPA/GQA and K/V cache writes, MLP, residual adds, final norm, and LM head. The existing `Backbone` only selects the five kernel wrappers through `Slots`; it does not replace those operations or own a separate model/cache implementation.

The evaluator's `load_submission` imports `solution.py` and uses its `Backbone` if present. For E2E checks it creates the baseline `SlotBackbone`, clones submission weights unless `--share-weights` is selected, constructs the submission backbone, then calls `prefill` and `decode` through `evaluate_e2e`.

## Tensor layout and dependency notes

- Model activations are `[B,T,hidden]`; model weights are loaded by [gdnbench/weights.py](../gdnbench/weights.py) as bf16 CUDA tensors with the `model.language_model.` prefix removed. The LM head is tied to `embed_tokens.weight`.
- GDN qkv is `[B,T,3*H*D]`, ordered q/k/v segments; `a` and `b` are `[B,T,H]`; z/output are `[B,T,H*Dv]`. Kernel slot inputs are made contiguous by the reference model.
- Attention q is reshaped to `[B,n_heads,T,head_dim]`; K/V cache is `[B,n_kv_heads,max_len,head_dim]`. RoPE uses runtime `dims.rotary_dim`, not an assumed full-head rotation.
- The MLP applies gate and up projections to the same normalized input, multiplies `silu(gate)` by `up`, then applies down projection.
- `dims` and layer order come from checkpoint `config.json` via [gdnbench/config.py](../gdnbench/config.py). Use these fields rather than hardcoding an assumed attention pattern in the custom implementation.

## Missing components for a fully custom Backbone

1. A custom model/layer container constructed from the checkpoint weight dictionary and `dims`; currently only `Qwen35` supplies this.
2. Custom `prefill`/`decode` orchestration and a cache owned by the submission, including position, attention K/V, per-layer conv state, and per-layer FP32 recurrent state.
3. The full-attention path: q/gate split, q/k norms, partial RoPE, GQA/SDPA, K/V cache handling, gating and output projection.
4. All non-slot model operations: embedding, input/post/final norms, projections, MLPs, residuals, and tied LM head.
5. Cache reset and boundary handling for new batches, short prompts, variable prompt lengths, and the maximum decode horizon.

## Proposed custom Backbone architecture

- Add a submission-owned model implementation (for example `my_submission/custom_backbone.py`) with the exact constructor and methods required by [gdnbench/backbone.py](../gdnbench/backbone.py): `__init__(weights,dims)`, `prefill(input_ids,max_len)`, `decode(input_ids)`.
- Keep the present slot-backed class available as a named fallback in `solution.py`; expose the new class as `Backbone` only after it implements the same observable contracts.
- Build per-layer dictionaries from the same checkpoint keys used by `Qwen35`; keep source weight tensors read-only. Initially retain bf16 projections/activations and the reference FP32 accumulation semantics.
- Reuse the five existing submission kernel functions at their current call boundaries. Use PyTorch functional operations/SDPA for unoptimized projections, norms, MLP, RoPE, and full attention in the first behaviorally faithful version.
- Own an explicit cache with the reference shapes and position rules. Prefill initializes all states; decode mutates only the current layer's conv/SSM states and attention cache positions.
- Add fusion, prepacking, buffer reuse, and graph capture only after this implementation passes the E2E correctness gate and has a profiling baseline.

## Prefill implementation milestones

1. **Weight/layer construction:** map every key and layer type from `weights`/`dims`; check missing key names, shape, dtype, device, and tied LM-head use.
2. **Cache and embedding path:** create/reset cache for each new batch; embed tokens and compute absolute-position RoPE values.
3. **GDN layer:** implement reference projection ordering and invoke prefill conv -> GDN prefill -> gated RMSNorm -> output projection. Confirm returned conv tail and FP32 SSM state shapes.
4. **Full-attention layer:** match q/gate split, q/k normalization, rotary prefix, cache writes, `enable_gqa`, causal prefill SDPA, output gate and projection.
5. **Residual/MLP/final path:** match both residual additions, norm ordering, gate/up/down order, final norm, and tied output projection. Return only last-position logits for `prefill`.

## Decode implementation milestones

1. Require one token per sequence and validate `cache.length + 1 <= max_len`.
2. Use absolute `cache.length` for RoPE and attention cache writes.
3. For each GDN layer, update its conv cache before invoking GDN decode; preserve FP32 recurrent state and in-place update semantics.
4. For attention layers, write current K/V, attend to the prefix through the current token, and preserve the reference noncausal single-query SDPA behavior.
5. Run the same residual, MLP, final norm and tied LM projection as prefill; increment length exactly once.
6. Exercise repeated teacher-forced decode steps to detect stale state, wrong position, and cache aliasing errors.

## Correctness and validation strategy

1. Validate isolated layer helpers against `Qwen35` on CUDA tensors before changing the evaluator-facing class. Compare outputs and persistent caches, not just final logits.
2. Test prefill batches and lengths covering B=1 and varied B, T=1, T<4, lengths around the GDN chunk boundary (64), nonmultiples of 64, and prompts up to 4096.
3. Test decode for several consecutive steps, both GDN and attention caches, and the maximum allowed 256 decode steps. Verify state updates after every step.
4. Run `python evaluate.py my_submission --e2e-only --quick`. The evaluator's dev set checks tie-aware top-1 over all prompt and teacher-forced continuation positions, finite logits, and mean KL. Required thresholds are top-1 >= 0.98 and mean KL <= 1e-2 from `gdnbench/settings.py`.
5. Only after correctness passes, compare all four configured prefill/decode timing scenarios. The evaluator's quick mode reduces rounds but retains the scenario shapes; do not report speedup as proof of correctness.
6. Expand to unquick/full development validation before declaring robust support for the hidden-test limits: B up to 64, prompts up to 4096, and up to 256 decode steps. Keep all tolerances and evaluator code unchanged.

## Performance opportunities (profile before prioritizing)

- **Projection fusion:** concatenate output rows for GDN qkv/z/a/b projections that consume the same x; concatenate attention q/k/v projections; fuse MLP gate/up projections. This reduces launch count but adds packed-weight storage or requires a custom fused matmul. Measure memory cost as well as latency.
- **Weight prepacking:** pretranspose/concatenate weights once in `__init__` for the chosen projection kernels. Avoid retaining both packed and unneeded unpacked copies; the evaluator already holds the base model and gives a private submission copy by default.
- **Normalization/projection fusion:** combine RMSNorm with a following projection where numerical behavior can be preserved. The current norm computes in FP32 and casts to activation dtype; verify this exact rounding point.
- **Memory reuse:** reuse per-layer scratch and hidden buffers where lifetimes do not overlap; reduce `torch.cat`/reshape materializations in RoPE and attention. Keep cache storage stable and do not alias live residuals or layer outputs.
- **GDN prefill:** profile the six launch stages and large q/k/v, A, Tinv, u/w, h, and vn buffers. The chunk-sequential state pass and precision conversions are separate trade-offs; do not change them without correctness and memory measurements.
- **Attention:** keep SDPA's GQA and causal semantics; profile cache reads and SDPA backend selection across prompt and decode lengths before replacing it.
- **CUDA Graphs:** decode is a candidate because it repeats one-token work with fixed batch/cache addresses. Capture requires static buffers and stable shapes. Current reference code changes host-side cache length, RoPE positions, and attention-prefix view length each step; a graph design must handle these dynamically without attending to future cache entries. Capture only after cache/state correctness is stable.
- **Avoid synchronization:** keep work on PyTorch's current stream; do not add `.item()`, explicit device synchronization, or cross-stream work.

## Correctness risks and hidden-test considerations

- Wrong layer order or using a hardcoded pattern instead of `dims.layer_types`.
- Applying ordinary RMSNorm instead of zero-centered `1 + weight`, changing norm epsilon, or changing the FP32 accumulation/cast points.
- RoPE wrong offset, rotary prefix length, rotate-half convention, or sin/cos dtype.
- Incorrect attention causal mask or GQA head mapping; decode must see prior tokens and current token only.
- Off-by-one or stale K/V writes; cache length must advance exactly once after a successful full forward.
- GDN convolution tail initialization for prompts shorter than K; in-place decode shift and append order.
- GDN state indexed/transposed incorrectly (`[key_dim,value_dim]`), decayed after rather than before the delta update, or accidentally cast from FP32.
- Custom kernels rely on contiguous inputs and the model currently provides them; a new path must preserve layouts or make deliberate, correct contiguous copies.
- Chunk padding at T not divisible by 64 and GDN prefill final state.
- Private weight-copy semantics: do not mutate weights, especially if evaluation uses `--share-weights`; avoid memory duplication that can OOM when the evaluator holds base and submission weights simultaneously.
- No benchmark-specific input detection, cached results, skipped layers/tokens, or fake logits. The hidden test varies batch/prompt shapes within the documented limits.

## Source map

- Model pipeline and cache: [gdnbench/model.py](../gdnbench/model.py), interface: [gdnbench/backbone.py](../gdnbench/backbone.py)
- Weights/config/dimensions: [gdnbench/weights.py](../gdnbench/weights.py), [gdnbench/config.py](../gdnbench/config.py)
- Reference math: [gdnbench/reference.py](../gdnbench/reference.py)
- Shapes, limits, scenarios: [gdnbench/settings.py](../gdnbench/settings.py)
- Submission loading and E2E harness: [gdnbench/slots.py](../gdnbench/slots.py), [gdnbench/e2e_bench.py](../gdnbench/e2e_bench.py), [evaluate.py](../evaluate.py)
- Explanatory handout: [CODEBASE.md](../CODEBASE.md), [GDN_Kernel_Challenge.pdf](../GDN_Kernel_Challenge.pdf)
