# Phase 2 Static Optimization Notes

These are source-level opportunities only. There are no measured speedups,
latencies, or GPU resource figures in this report. Tile/warp settings were not
changed because this host has no CUDA device or Triton compiler.

## Current implementation and opportunities

### GDN prefill

- **Current:** six Triton launches create normalized/layout buffers, a
  per-chunk 64x64 KKT matrix, its triangular inverse, U/W, chunk-boundary state
  and per-token VN, then output. Scratch lifetimes are shortened by explicit
  deletion after last consumers.
- **Opportunity:** quantify scratch peaks on L4. The chunk matrix, inverse, U/W,
  H, VN, and Q/K/V buffers create substantial temporary storage, particularly
  as B, H, T, or D grows. Investigate buffer reuse, fusing preparation with a
  consumer, or reducing intermediate writes only after profiling and parity
  checks.
- **Expected benefit:** lower peak allocator pressure and potentially fewer
  global-memory reads/writes or launches.
- **Risk:** aliasing/reuse across asynchronous launches can corrupt live
  intermediates; fusion may increase register/shared-memory pressure. Preserve
  all chunk-tail initialization and exact state dependencies.
- **Numerical risk:** intermediate storage currently rounds to qkv dtype in
  several stages. Changing layout or precision can shift output/state error
  against the all-fp32 reference.

### GDN decode

- **Current:** value-column tiles make state writes disjoint and fuse decay,
  delta update, writeback, and output. q/k are loaded per value tile.
- **Opportunity:** profile whether repeated q/k loads across tiles or
  `BLOCK_V=32` limits performance; compare tile widths and warp counts only on
  the target GPU.
- **Expected benefit:** potentially less repeated input traffic or better
  occupancy for specific batch/head dimensions.
- **Risk:** larger tiles increase per-program state/register footprint and can
  reduce occupancy; different reduction layouts can alter rounding. Repeated
  decode state error must remain within the official tolerance.

### Gated RMSNorm

- **Current:** one fused kernel performs fp32 square/reduction, epsilon addition,
  reciprocal square root, weight multiplication, and SiLU gating. D is padded
  to a power of two and masked.
- **Opportunity:** profile `BLOCK_R` and warp settings by N/D, and quantify
  wasted padded columns for non-power-of-two D.
- **Expected benefit:** better occupancy or fewer inactive lanes on a shape
  family; no benefit is asserted without measurements.
- **Risk:** larger row tiles can increase register use; reduction topology and
  eps placement must preserve fp32 accumulation and output rounding.

### Conv1D prefill

- **Current:** K=4 bf16 uses a register sliding window and packed state/weight
  access; generic K and dtypes use the reference.
- **Opportunity:** measure launch overhead and channel/timestep tile utilization
  for short sequences, partial channel tiles, and model-sized C. Consider other
  specialized K values only if the model actually uses them.
- **Expected benefit:** only a measured reduction in repeated loads or fallback
  overhead; no GPU evidence is currently available.
- **Risk:** packed words require correct alignment and exact bf16 element order;
  short-sequence state padding and causal left padding must remain unchanged.

### Conv1D decode

- **Current:** K=4 bf16 has packed single- and multi-batch paths; generic K uses
  a compile-time loop and updates state in place.
- **Opportunity:** profile batch/channel tile choices and generic K launch
  overhead. The packed path may benefit from fewer repeated weight loads for
  larger batches, but it must be measured.
- **Expected benefit:** possible lower memory transactions or improved batch
  reuse.
- **Risk:** keep state mutation exact and race-free across tiles; preserve
  generic mixed-dtype state casts and K=1 behavior.

## Cross-kernel shape and robustness changes

- Wrappers now validate the documented tensor ranks and matching shape
  relationships before dispatch. This protects fast-path pointer arithmetic
  from malformed dimensions and makes invalid inputs fail explicitly.
- GDN fast paths accept only fp16/bf16/fp32 qkv, with fp32 recurrent decode
  state; otherwise they use the reference implementation.
- These are safety/dispatch corrections, not performance optimizations.

## Recommended next steps

1. On a CUDA/Triton host, run the full test suite and official kernel validator;
   record skipped GPU tests as executed only after they actually run.
2. Validate GDN prefill odd/partial chunks, all supported dtypes, final state,
   and prefill-to-decode continuation against official tolerances.
3. Validate repeated GDN decode state drift, non-default streams, packed
   convolution state updates, and RMSNorm odd/large dimensions.
4. Profile per-kernel latency, memory traffic, occupancy/registers, and GDN
   prefill scratch allocation on the NVIDIA L4.
5. Change one tile/lifetime/dtype choice at a time, rerun correctness, then
   compare performance on identical benchmark shapes. Do not alter official
   thresholds or tolerances.
