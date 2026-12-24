# Performance & Memory Optimization Report

**Generated:** 2026-12-24 (UTC)  
**Target GPU:** NVIDIA L4 (24 GB VRAM, Ada Lovelace SM 8.9, 58 SMs, 48 MiB L2, ~300 GB/s memory bandwidth)  
**Optimization Execution Status on L4:** **PENDING** (no L4 profiling, tuning, or measured speedup claimed)

---

## 1. Existing Implemented Optimizations (Pending L4 Measurement)

| Optimization | File | Mechanism | Measured L4 Result |
|---|---|---|---|
| Early scratch-reference release | `my_submission/kernels/gdn_prefill.py` | Releases `A_buf`, `Tinv_buf`, `v_buf`, `beta_buf`, `u_buf`, `w_buf`, and post-`forward_o` intermediates immediately after final same-stream consumers (`gdn_prefill_baseline` retained for A/B). | **PENDING** (`gdn_prefill_memory_lifetime.json`) |
| In-place residual accumulation | `my_submission/custom_gdn_prefill.py` | Uses `h.add_(x)` instead of allocating new `[B, T, hidden]` tensors per residual addition (48 allocations per forward pass). | **PENDING** |
| Packed `uint64` causal conv1d + register sliding window | `conv1d_prefill.py`, `conv1d_decode.py` | Packs 4 bf16 weights/states into coalesced `uint64` words; bit-shift unpacks to fp32 in registers. | **PENDING on L4** |
| Column-tiled single-pass recurrent state | `gdn_decode.py` | Tiles `S[128, 128]` across `BLOCK_V=32` columns so fp32 state is read/written once per decode step. | **PENDING on L4** |
| Fused gated RMSNorm | `gated_rmsnorm.py` | Fuses RMS reduction, `rsqrt`, `silu(z)`, and weight scaling into a single kernel with fp32 accumulation. | **PENDING on L4** |

No speculative kernel launch-default changes (`BLOCK_V`, `BLOCK_C`, `BLOCK_R`, `CHUNK_T`, `num_warps`, `num_stages`) were applied without L4 profiling evidence.

---

## 2. Static Tensor-Lifetime Estimates (NOT Measured VRAM)

Computed by `scripts/analyze_gpu_memory.py` (`H=16, D=128, CHUNK=64, bf16`), saved in `my_submission/reports/gpu_memory_analysis.json`. These sums **exclude** input tensors, allocator fragmentation, compiler/workspace buffers, and model weights.

| Workload | Baseline Static Live Bytes | Early-Release Static Live Bytes | Estimated Difference |
|---|---:|---:|---:|
| `B=1, T=4096` | `177,733,632 B` (169.50 MiB) | `118,751,232 B` (113.25 MiB) | `58,982,400 B` (56.25 MiB, 33.19%) |
| `B=4, T=2048` | `357,564,416 B` (341.00 MiB) | `239,599,616 B` (228.50 MiB) | `117,964,800 B` (112.50 MiB, 32.99%) |
| `B=1, T=16384` | `707,788,800 B` (675.00 MiB) | `471,859,200 B` (450.00 MiB) | `235,929,600 B` (225.00 MiB, 33.33%) |
| `B=8, T=4096` | `1,421,869,056 B` (1356.00 MiB) | `950,009,856 B` (906.00 MiB) | `471,859,200 B` (450.00 MiB, 33.19%) |

**Measured GPU peak allocated/reserved VRAM (`torch.cuda.max_memory_allocated` / `max_memory_reserved`):** **NOT MEASURED** (`PENDING` in `my_submission/reports/gdn_prefill_memory_lifetime.json`).

---

## 3. Prioritized L4 Optimization Roadmap (Execute Post-Correctness)

1. **`gdn_prefill` (highest impact — kernel + prefill E2E):**
   - **In-place `vn_buf` aliasing onto `u_buf`:** In `_chunk_fwd_h_kernel`, `u_i` is read once into registers before `vn_i` is written for chunk `i`. Reusing `u_buf` eliminates one `[B, H, T_pad, D]` allocation (`-16 MiB` at `1×4096`, `-64 MiB` at `1×16384`, `-128 MiB` at `8×4096`).
   - **Fuse `_chunk_kkt_kernel` + `_solve_tril_64x64_kernel` (+ optionally `_chunk_uw_kernel`):** Eliminates `A_buf` (fp32: 16–128 MiB), `Tinv_buf` (8–64 MiB), and 1–2 kernel launches.
   - **Fuse `_chunk_fwd_h_kernel` + `_chunk_fwd_o_kernel` / tune `BLOCK_V`:** Eliminates `h_buf` (32–256 MiB) DRAM round-trip when `B*H*(D/BLOCK_V)` fills L4's 58 SMs; sweep `BLOCK_V ∈ {16, 32, 64}`, `num_warps ∈ {2, 4, 8}`, `num_stages ∈ {1, 2, 3}`.
2. **`gdn_decode` (highest impact — decode E2E):**
   - Current `B=1` launches `16 * 4 = 64` blocks on 58 SMs (mild tail wave). Sweep `BLOCK_V ∈ {8, 16, 32, 64}`, `num_warps ∈ {1, 2, 4}`, and compare `evict_first` vs default cache policy per batch size (`B=32` single-layer state is 32 MiB, fits L4's 48 MiB L2; 18-layer E2E is 576 MiB).
3. **Full `Backbone` (40 points — Part 2):**
   - Capture **CUDA Graphs** for decode (static preallocated KV/conv/SSM buffers per batch size) to eliminate Python/kernel launch overhead.
   - **Fuse projections** (`qkv+z+a+b` in GDN, `q+k+v` in attention, `gate+up` in MLP) and add fused Triton kernels for `rmsnorm_zc`, partial RoPE, and SwiGLU.
4. **`conv1d_decode`, `conv1d_prefill`, `gated_rmsnorm`:**
   - `conv1d_decode` `B=1`: change `BLOCK_C=128` (48 blocks, 10 idle SMs on L4) → sweep `BLOCK_C ∈ {32, 64, 128}`.
   - `conv1d_prefill`: sweep `CHUNK_T ∈ {16, 32, 64}`, `BLOCK_C ∈ {64, 128, 256}`; consider packing `conv_state` directly from loop registers instead of reloading last 4 tokens.
   - `gated_rmsnorm` `N > 131072`: replace `BLOCK_R=1, num_warps=4` (1 bf16/thread) with swept `BLOCK_R ∈ {4, 8, 16}` for 128-bit vector loads.
