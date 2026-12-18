# Gated DeltaNet Custom Prefill Implementation Plan

## Scope and evidence

This is a static implementation plan; no code, tests, benchmarks, or GPU jobs were run for it. Memory figures below are arithmetic estimates from the current kernel allocations and challenge dimensions, not measured peak GPU memory.

The scope is to replace the inherited **GDN prefill branch** and explicitly own the one-token GDN decode branch while preserving the surrounding model behavior. It is not a plan to rewrite full attention, the MLP, or the complete model. The implementation reuses the existing submission kernels without changing their interfaces or source.

An important baseline fact: the current submission already supplies custom `conv1d_prefill`, `gdn_prefill`, and `gated_rmsnorm` through `Slots`. `Qwen35._gdn` in [gdnbench/model.py](../gdnbench/model.py) calls those slots during prefill. The inherited work around them is chiefly the four separate PyTorch projections and model-level orchestration; this plan targets that seam rather than describing the current GDN math as a reference-kernel call.

## Reference prefill execution

`SlotBackbone.prefill(input_ids, max_len)` creates a new cache, then calls `Qwen35.forward`. At position zero, `forward` embeds `[B,T]`, computes RoPE values, and iterates layers in runtime `dims.layer_types` order. Each layer performs input zero-centered RMSNorm, its attention branch, a residual addition, post-attention RMSNorm, the gate/up/down MLP, and another residual addition. Final RMSNorm and the tied embedding-weight LM projection produce logits; the cache length advances by `T`.

For each GDN layer, `Qwen35._gdn` receives the already normalized `[B,T,hidden]` activation and:

1. Computes separate `qkv`, `z`, `b`, and `a` projections.
2. Calls `conv1d_prefill(qkv, conv_w)`, storing the last `K` *input qkv* values in the convolution cache. Short prompts are zero-padded in the input dtype.
3. Calls `gdn_prefill` with the convolved qkv and gates. Its initial recurrent state is zero; it returns `[B,T,H,Dv]` output and `[B,H,Dk,Dv]` FP32 final state.
4. Calls gated RMSNorm on flattened token/head rows, then applies the GDN output projection.

The full-attention path, residuals, all model norms, MLPs, embedding, RoPE, and LM head remain PyTorch operations. Attention cache writes occur in the full-attention branch, not the GDN branch.

## Tensor shapes, layouts, and dtypes

`B`, `T`, and hidden dimensions are runtime values. `H = dims.lin_heads`, `Dk = dims.lin_dk`, `Dv = dims.lin_dv`, `C = dims.conv_dim`, and `K = dims.conv_k`. The challenge checkpoint uses `H=16`, `Dk=Dv=128`, `C=6144`, and `K=4`; the custom kernel currently assumes equal key/value dimensions and q/k/v segments of equal width.

| Stage or tensor | Shape | Layout | Expected dtype / contract |
|---|---|---|---|
| Layer input `x` | `[B,T,hidden]` | Contiguous row-major activation | Model dtype (bf16 in challenge); already input-normalized when passed to `_gdn` |
| qkv projection | `[B,T,3*H*D]` | q, k, v contiguous segments in that order | Model dtype |
| z projection | `[B,T,H*Dv]` | Token-major | Model dtype |
| a, b projections | Each `[B,T,H]` | Token-major | Model dtype |
| Convolution weights | `[C,K]` | Channel-major | Model dtype |
| Convolved qkv | `[B,T,C]` | Contiguous before GDN slot call | Model dtype |
| Convolution cache | `[B,C,K]` | Channel-major tail | Model dtype; exact copy of the input qkv tail, zero-padded for `T<K` |
| GDN parameters | `A_log`, `dt_bias`: `[H]` | Head-major | FP32 |
| GDN q, k, v scratch | `[B,H,T_pad,D]` | Head-major, time padded to `T_pad=ceil(T/64)*64` | Stored model dtype by the current kernel; q/k are normalized in FP32 before cast |
| GDN `gc`, `beta` | Each `[B,H,T_pad]` | Head-major | FP32; chunk-local cumulative log-decay and sigmoid gate |
| Intra-chunk matrix `A` | `[B,H,N,64,64]`, `N=ceil(T/64)` | Per-head, per-chunk matrices | FP32 |
| `T_inv` | `[B,H,N,64,64]` | Same matrix ordering | Model dtype in the current kernel |
| `u`, `w`, `vn` | Each `[B,H,T_pad,Dv]` (equal D for current model/kernel) | Head-major | Model dtype in the current kernel |
| Chunk-start state `h` | `[B,H,N,Dk,Dv]` | Per-head, per-chunk matrix | Model dtype in the current kernel |
| Final recurrent state | `[B,H,Dk,Dv]` | Key dimension then value dimension | FP32; zero-initialized by prefill and returned for later decode |
| GDN output `o` | `[B,T,H,Dv]` | Token-major, contiguous | Model dtype |
| Gated RMSNorm input/output | `[B*T*H,Dv]` | One row per token and GDN head | Input/output model dtype; shared per-head weight `[Dv]` |
| GDN output projection | `[B,T,hidden]` | Token-major | Model dtype |

The active slot contract also expects contiguous inputs. In the reference model, projections produce contiguous outputs and qkv is explicitly made contiguous after convolution. A replacement must preserve these assumptions or deliberately create the needed contiguous tensors.

## Recurrent math and precision contracts

The reference implementation in [gdnbench/reference.py](../gdnbench/reference.py) computes its GDN prefill math in FP32 with TF32 disabled, then casts output back to the input dtype. For each token, q and k are L2-normalized; q is additionally scaled by `Dk**-0.5`. The gates are:

```text
g_t    = -exp(A_log) * softplus(a_t + dt_bias)
beta_t = sigmoid(b_t)
```

For one recurrent step, with state indexed `[key_dim, value_dim]`:

```text
S <- exp(g_t) * S
delta <- beta_t * (v_t - S^T @ k_t)
S <- S + k_t[:, None] @ delta[None, :]
o_t <- S^T @ q_t
```

Prefill starts with zero `S`. The chunkwise implementation computes local cumulative decay, solves a unit-lower-triangular system, forms `u/w`, then advances the FP32 state chunk by chunk. The current custom kernel keeps `gc` and `beta` in FP32, builds `A` and solves in FP32, but stores `T_inv`, `u`, `w`, `vn`, and chunk-start `h` in the input dtype. The state accumulator and returned state stay FP32. These BF16 rounding points are a known numerical difference from the reference and must not be changed casually.

`gdnbench/settings.py` defines GDN-prefill output and state limits separately: each requires `rel_l2 <= 1.5e-2`; `max_rel <= 3e-2` for output and `2.5e-2` for state. Do not alter these tolerances. The convolution state is compared exactly.

## Proposed custom architecture

The submission-owned GDN model subclass is implemented in [custom_gdn_prefill.py](./custom_gdn_prefill.py) as `CustomGDNModel`. It subclasses `Qwen35` and owns the `_gdn` prefill and one-token decode dispatch. The inherited `Qwen35.forward` continues to provide embeddings, cache handling, attention, residuals, MLPs, final normalization, and logits. Decode calls the existing convolution and GDN decode slots with the layer's cached state; the GDN state is updated in place.

`solution.py` now exposes a `Backbone` wrapper that constructs the custom model and existing submission `Slots`. `SlotBackboneFallback` retains the previous slot-backed model orchestration as a fallback.

### Pseudocode

```text
class CustomGDNModel(Qwen35):
    _gdn(i, layer, x, cache, slots, decode):
        B, T, _ = x.shape
        qkv = linear(x, layer.qkv)
        z   = linear(x, layer.z)
        b   = linear(x, layer.b)
        a   = linear(x, layer.a)

        if decode:
            q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], layer.conv_w)
            o = slots.gdn_decode(q1.contiguous(), a[:, 0].contiguous(),
                                 b[:, 0].contiguous(), layer.A_log,
                                 layer.dt_bias, cache.ssm[i])
        else:
            qkv, cache.conv[i] = slots.conv1d_prefill(qkv, layer.conv_w)
            o, cache.ssm[i] = slots.gdn_prefill(
                qkv.contiguous(), a, b, layer.A_log, layer.dt_bias
            )
        y = slots.gated_rmsnorm(
            reshape(o, [B*T*H, Dv]), reshape(z, [B*T*H, Dv]),
            layer.norm_w, dims.eps
        )
        return linear(reshape(y, [B,T,H*Dv]), layer.out)
```

The pseudocode deliberately preserves projection order, the current slot calls, the prefill state reset, and dtype/cast boundaries. The enclosing inherited `forward` remains responsible for the rest of the model.

## Kernel integration strategy

1. Keep the existing `conv1d_prefill`, `gdn_prefill`, and `gated_rmsnorm` function signatures unchanged and invoke them through `Slots`.
2. Keep the four projections separate initially. Route prefill through `conv1d_prefill`/`gdn_prefill` and decode through `conv1d_decode`/`gdn_decode`, preserving the existing slot signatures and operation ordering.
3. Preserve the prefill-returned FP32 `[B,H,Dk,Dv]` state in `cache.ssm[i]`. During decode, pass that same state tensor to `gdn_decode` for its in-place update and pass the convolution state to `conv1d_decode` for its in-place shift.
4. Only after parity passes, evaluate projection fusion as an isolated change. Prepack weights once during construction, not on each prefill. A single concatenated `F.linear` produces strided output views when split by projection, so contiguous copies may be needed for current kernels; include those copies in timing and memory measurements. A fused projection is an experiment, not an assumed win.
5. Do not change the Triton kernel implementations in this task. If profiling later shows the GDN scratch buffers dominate, make that a separately scoped kernel work item with its own correctness and memory validation.

## Allocation, transfer, and optimization analysis

The four independent projections currently launch separate PyTorch linear operations. The GDN slot path then allocates multiple scratch tensors. For the challenge dimensions and current `CHUNK=64` kernel, the following sums are calculated from the allocations in `gdn_prefill.py`; they include that function's q/k/v, gate, matrix, recurrence, state, and output tensors, but exclude the incoming qkv/a/b, convolution outputs/state, model activations, allocator reserve, and any framework workspaces.

| Shape | `T_pad` | Nominal simultaneously referenced GDN-prefill allocations |
|---|---:|---:|
| `B=1, T=4096` | 4096 | 169.5 MiB |
| `B=4, T=2048` | 2048 | 341.0 MiB |
| `B=1, T=16384` | 16384 | 675.0 MiB |
| `B=64, T=4096` | 4096 | 10,848 MiB (~10.6 GiB) |

These are static allocation totals, not observed peak memory. They show that memory grows approximately linearly with batch and padded sequence length; a maximum batch and maximum prompt combined can be materially more demanding than the evaluator's individual timing scenarios. Future validation must measure actual peak allocation on supported hardware.

Prioritized opportunities to investigate after a correct custom branch exists:

- **Projection launches:** profile the four GDN projections. Test packed projections only if output views/copies and weight residency do not erase the launch savings. With challenge dimensions, concatenating qkv/z/a/b projection weights represents about 16.1 MiB per GDN layer (about 289 MiB across 18 layers); whether this is net extra storage depends on releasing the original references, and initialization peak must be measured.
- **Repeated activation materialization:** verify whether `.contiguous()` after convolution and the `reshape` calls are no-ops for the actual outputs. Do not remove them unless the slot layout contract remains satisfied.
- **Scratch lifetime and peak memory:** profile the actual GDN call's allocated and reserved memory; the current local references keep its intermediate buffers live through the function. Buffer reuse or in-place `A`/`T_inv` would require kernel-level correctness analysis and is not part of the first implementation.
- **Chunk recurrence parallelism:** the current forward-state kernel loops sequentially over chunks and uses `BLOCK_V=32`; the output kernel parallelizes over chunks. Profile long prompts and small batches before considering launch-parameter changes or fusing the output pass into recurrence, since fusion may trade memory traffic for lower chunk-level parallelism.
- **Repeated decode execution:** the current decode kernels already fuse the convolution shift/output and the GDN decay, delta update, state store, and readout. The inherited `SlotBackbone.decode` still executes the model-level one-token forward, including projections, attention, MLP, and RoPE. The explicit GDN dispatch preserves in-place cache access but does not reduce those model-level launches; assess any further gains with GPU profiling before considering precomputed RoPE or graph capture.
- **Numerical fusion boundary:** do not fuse the preceding zero-centered RMSNorm or change BF16 cast locations in the first version. The norm computes FP32 then casts to model dtype before projections; moving that boundary changes the inputs to every projection.
- **Data movement:** keep all weights and activations on the current CUDA device and stream. Do not add CPU staging, `.item()`, explicit synchronization, or host copies.

## Correctness and performance validation strategy

1. **Slot-level GDN prefill:** run the existing check and benchmark cases, including odd lengths and real layer activations:

   ```powershell
   python evaluate.py my_submission --slots gdn_prefill --kernels-only --quick
   ```

   `gdnbench/kernel_bench.py` compares output and FP32 state with `gdnbench/reference.py`, checks shape/dtype/finiteness and unchanged inputs, and rechecks correctness during timing. Relevant configured shapes include correctness cases `(1,1)`, `(2,37)`, `(1,64)`, `(3,1000)` and benchmark cases `(1,4096)`, `(4,2048)`, `(1,16384)`. Real activations are captured from multiple GDN layers.

2. **Convolution boundary:** validate the existing conv slot on `T<K`, `T=1`, and multi-token prompts, especially exact tail state:

   ```powershell
   python evaluate.py my_submission --slots conv1d_prefill --kernels-only --quick
   ```

3. **Custom prefill model parity:** compare the custom model's final-position logits, per-layer GDN output, convolution state, and SSM state against `Qwen35` with baseline slots on the same weights and token IDs. Cover batch sizes greater than one, prompt lengths 1, 3, 4, 63, 64, 65, 127, 128, 129, nonmultiples of 64, and longer prompts. Verify exact shapes, expected dtypes, finite values, and the unchanged evaluator tolerances.

4. **Prefill-to-decode cache handoff:** after each tested prefill, feed identical teacher-forced tokens to baseline and custom backbones for multiple steps. Confirm the prefill-created convolution and SSM states are the states consumed by decode, and that full-attention caches and `cache.length` remain correct. Decode implementation itself remains inherited and out of scope.

5. **End-to-end gate:** after isolated comparisons pass, run:

   ```powershell
   python evaluate.py my_submission --e2e-only --quick
   ```

   The evaluator requires finite logits, tie-aware top-1 agreement of at least `0.98`, and mean KL no greater than `1e-2` (`gdnbench/settings.py`). Also record per-scenario prefill latency and peak allocated memory; correctness passing is not evidence of speedup.

6. **Optimization comparisons:** record a pre-change baseline and one change at a time. Compare identical shapes and inputs, including the configured E2E prefill scenarios (`B=1,T=4096` and `B=8,T=512`). Report measured latency, speedup, `rel_l2`, `max_rel`, and peak memory only after commands actually run. Do not launch Modal as part of this plan.

## Implementation milestones

| Milestone | Work and completion evidence |
|---|---|
| 0. Freeze contracts | Record current reference-slot behavior, shapes, tolerances, layout assumptions, and current local baseline status. No source changes. |
| 1. Add isolated custom model | Implemented in `my_submission/custom_gdn_prefill.py`: a `Qwen35` subclass owns both `_gdn` branches and retains four independent projections and existing slot functions. |
| 2. Add Backbone wiring | Implemented in `solution.py`: the evaluator-facing wrapper constructs the custom model while retaining `SlotBackboneFallback`; inherited cache lifecycle and full-model forward remain intact. |
| 3. Prove branch parity | Run slot tests and compare custom vs baseline logits, per-layer outputs, convolution tails, and FP32 SSM state across short, boundary, batch, and long-sequence cases. Do not proceed on a mismatch. |
| 4. Measure path costs | Profile each projection and slot call, whole prefill latency, and actual memory peak on the evaluator's supported GPU. Establish an apples-to-apples baseline before changing execution. |
| 5. Trial one projection optimization | Evaluate one fusion/prepacking strategy, including strided-view materialization, initialization memory, output cast behavior, and custom-vs-reference accuracy. Keep it only if measured latency improves without correctness or memory regression. |
| 6. End-to-end verification | Run quick E2E correctness and timing, inspect all prefill scenarios, then expand correctness coverage toward documented batch/prompt limits. Retain the old Backbone as fallback until parity is established. |

## Scope boundaries and remaining risks

- Do not replace attention, MLP, residual, RMSNorm, embedding, or LM-head code in this milestone.
- Do not alter the existing Triton kernels or evaluator tolerances in the first custom-branch implementation.
- The current GDN kernel assumes equal `Dk` and `Dv` and a q/k/v concatenation of three equal segments; verify runtime dimensions against this contract before dispatch.
- The current chunk size is 64 and padding must not alter final state or output at sequence tails.
- A fused projection may change accumulation/rounding behavior and generate non-contiguous slices; correctness and copy costs are unresolved until measured.
- The static memory total omits model activations and framework workspaces, so it may understate actual peak memory.
- No local or L4 performance values are claimed in this plan.
