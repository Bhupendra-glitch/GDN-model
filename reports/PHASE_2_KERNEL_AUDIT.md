# Phase 2 Triton Kernel Audit

## Executive summary

All five submission kernels, their public wrappers, the `solution.py` entry point,
`CustomGDNModel`, the canonical `gdnbench/reference.py` implementations, benchmark
contracts/tolerances, and existing CPU/GPU test paths were reviewed.

**Local status: static audit and CPU validation complete; GPU validation blocked.**
The host has PyTorch 2.7.0+cpu, no CUDA device, and no Triton installation. No
kernel was compiled or executed, no Modal job was started, and no GPU correctness
or speedup is claimed.

One high-severity input-safety issue was addressed: shape assumptions were not
checked before fast-path pointer arithmetic. Invalid widths or mismatched state
and channel shapes could enter Triton with incompatible indexing. The wrappers
now raise `ValueError` before dispatch. The GDN fast paths also now route qkv
dtypes outside fp16/bf16/fp32, and non-fp32 decode state, through the reference
implementation instead of attempting unsupported or lossy Triton operations.

No Critical defect in valid-contract kernel math was confirmed by static review.
The remaining principal risk is that kernel compilation, numerical parity,
in-place GPU state behavior, and performance all require a CUDA/Triton host.

## Severity summary

| Severity | Finding | Status |
|---|---|---|
| Critical | None confirmed | — |
| High | Fast-path tensor shape assumptions were not validated before pointer arithmetic. | Fixed with early shape checks and CPU regression tests. |
| Medium | GDN fast paths did not constrain qkv/state dtypes to the types their dot/state paths are designed for. | Fixed by reference fallback for unsupported qkv dtype or non-fp32 decode state; GPU regression added but skipped here. |
| Medium | Numerical parity of chunkwise GDN and repeated decode remains unverified on hardware. | Open validation item; not a confirmed defect. |
| Low | GDN prefill materializes many large scratch tensors and performs six launches. | Documented optimization opportunity; no speculative changes made. |

## Kernel-by-kernel findings

### 1. `gdn_prefill.py`

**Contract and shape flow**

- Input: `qkv [B,T,3*H*D]`, `a/b [B,T,H]`, and `A_log/dt_bias [H]`.
- Output: `o [B,T,H,D]` in qkv dtype and final recurrent state `[B,H,D,D]` in fp32.
- Uses six launches: preparation/layout, strict-lower KKT, triangular inverse,
  U/W products, chunkwise state recurrence, and output projection.
- Fast path requires contiguous CUDA inputs, `D >= 32`, `D % 32 == 0`, and
  power-of-two D; other supported shapes use the reference.
- `T_pad` is rounded to 64. Prep writes zero Q/K/V for tail positions and writes
  all padded gate rows; later unmasked chunk reads therefore remain in allocated
  and initialized storage.

**Numerical/state assessment**

- q/k normalization and q scaling, softplus decay, beta sigmoid, lower-triangular
  WY solve, and chunk-boundary S recurrence correspond structurally to
  `reference.prepare` and `reference.delta_rule_chunked`.
- `state` begins at zero, matching the reference prefill contract; state is
  written fp32 and returned rather than being an input.
- The implementation rounds intermediate matrices/vectors to qkv dtype in
  several steps (including the triangular inverse and U/W/H/VN buffers), while
  the reference performs its math in fp32. This is an expected parity risk,
  especially for bf16 and long sequences; only the official GPU tolerance checks
  can establish acceptability.
- Cumulative decay is non-positive for finite inputs under the formula, limiting
  exponentials to values no greater than one; NaN/Inf inputs still propagate.

**Finding/fix**

- **High, fixed:** the wrapper derived D by integer division and trusted gate and
  parameter shapes. A malformed qkv width could be truncated to a supported D,
  after which the kernel's assumed packed channel stride could address the
  wrong locations. The wrapper now checks ranks, exact gate/parameter shapes,
  positive head count/dimension, and divisibility of qkv width by `3*H`.
- **Medium, fixed:** unsupported qkv dtypes now use the reference path rather
  than reaching Triton dot operations.

**Remaining GPU checks:** D=128 model path; D fallback shapes; T=1, partial/full
64-token chunks and multi-chunk sequences; bf16/fp16/fp32; final fp32 state;
reference tolerances and repeatability. No such GPU check ran here.

### 2. `gdn_decode.py`

**Contract and memory assessment**

- Input: `qkv [B,3*H*D]`, `a/b [B,H]`, parameters `[H]`, state `[B,H,D,D]`.
- Output: `[B,H,D]`; state is updated in place.
- Grid partitions each head's value columns into disjoint tiles. Each program
  loads, decays, updates, stores, and reads back its own state columns; no
  inter-program state write overlap is evident.
- q/k normalization, `S <- decay*S`, delta update, and readout indexing match
  the recurrent reference's `[key,value]` state layout.

**Finding/fix**

- **High, fixed:** previously no validation ensured qkv width, gate dimensions,
  parameter dimensions, or state dimensions agreed with the inferred B/H/D.
  Wrappers now reject malformed shapes before launch.
- **Medium, fixed:** fast path is restricted to fp16/bf16/fp32 qkv and fp32
  state. Other qkv or state dtypes use the reference path, preserving reference
  semantics instead of silently rounding the persistent state.

**Remaining GPU checks:** repeated decode drift, state pointer identity, multiple
batches, output/state tolerances, and non-default stream behavior. Existing GPU
tests cover these but were skipped for lack of CUDA/Triton.

### 3. `gated_rmsnorm.py`

**Contract and numerical assessment**

- Input: x/z `[N,D]`, weight `[D]`; output same shape/dtype as x.
- RMS accumulation is fp32; `BLOCK_D=next_power_of_2(D)` and column masks cover
  odd widths. Weight is broadcast over rows. There is no separate bias in the
  reference formula.
- Empty N or D returns an empty tensor. For nonempty inputs, the kernel computes
  `mean(x*x)`, adds eps, applies reciprocal square root, multiplies by weight,
  then by `silu(z)`.
- The numerator and sigmoid are computed in fp32, which is consistent with the
  reference's explicit float conversion. Large D may increase padded work and
  register pressure.

**Finding/fix**

- **High, fixed:** mismatched x/z/weight dimensions were unchecked before a
  kernel assumed the same row-major D stride. The wrapper now validates ranks
  and exact shapes.

**Remaining GPU checks:** fp16/bf16/fp32 parity, odd dimensions, large row counts,
  empty inputs, launch resource behavior, and official tolerance. No unsupported
  dtype change was made because the kernel explicitly converts its math to fp32.

### 4. `conv1d_prefill.py`

**Contract and memory assessment**

- Input: x `[B,T,C]`, weight `[C,K]`; output y `[B,T,C]` and state `[B,C,K]`.
- Causal convolution uses the `K` previous/current samples, zero-padding before
  sequence start; state contains the final K inputs in reference order, with
  leading zero padding when `T < K`.
- The optimized path is bf16/K=4 only. It uses a sliding four-sample register
  window and packed uint64 weight/state access. Other cases use the reference.
- Tail channels and short sequence history are masked. The final chunk writes
  each state's channel words once.

**Finding/fix**

- **High, fixed:** x rank, weight rank, and channel agreement were not checked
  before the packed path's channel-based pointer arithmetic. The wrapper now
  checks those assumptions and requires positive K.

**Remaining GPU checks:** K=4 packed-word extraction, K != 4 reference fallback,
T<K state padding, unaligned weight fallback, tail channels, and output/state
parity. The uint64 fast path's alignment and exact bf16 copy are statically
consistent with the reference, not hardware-verified.

### 5. `conv1d_decode.py`

**Contract and memory assessment**

- Input x `[B,C]`, state `[B,C,K]`, weight `[C,K]`; output `[B,C]`.
- State is shifted left and x appended before output calculation; both fast and
  generic paths preserve that order and update the caller's state in place.
- K=4 bf16 fast paths shift packed uint64 rows; generic K shifts each state
  element and casts x to state dtype, matching the mixed-dtype reference state
  behavior.
- Channel and batch masks cover incomplete tiles; the K=4 batched grid uses
  disjoint batch/channel regions.

**Finding/fix**

- **High, fixed:** x/state/weight rank and matching `[B,C,K]` / `[C,K]` shapes
  were not validated before pointer indexing. The wrapper now validates shapes
  and positive K before fast or fallback dispatch.

**Remaining GPU checks:** K=4 packed state mutation, generic K (including K=1),
partial channel tiles, multiple batches, and state exactness. Existing GPU tests
remain skipped.

## Integration and tests reviewed

- `my_submission/solution.py` maintains all five required slot signatures and
  the `Backbone` entry point.
- `my_submission/custom_gdn_prefill.py` routes prefill/decode through those
  slots and carries convolution and SSM state through the model cache.
- `gdnbench/reference.py` was reviewed as the canonical implementation for all
  five ops, including prefill/decode continuity and fp32 GDN math.
- Reviewed benchmark shapes/tolerances in `gdnbench/settings.py`, evaluator
  comparison and in-place handling in `gdnbench/kernel_bench.py`, and GPU
  contract/memory-lifetime tests.

## Remaining risks and GPU validation required

1. Compile and run all five Triton paths on a CUDA/Triton host, especially the
   blockwise triangular inverse and its dot/layout requirements.
2. Run `python -m unittest discover -s tests -v` on that host so the 8 currently
   skipped GPU tests actually execute; skipped is not passed.
3. Run the official kernel correctness validator for benchmark and edge shapes,
   including state mutation and prefill/decode continuity.
4. Validate on an authorized NVIDIA L4 before making any performance claim.
5. Measure GDN prefill peak allocation and per-kernel latency before changing
   tile sizes, intermediate dtypes, scratch layout, or launch count.
