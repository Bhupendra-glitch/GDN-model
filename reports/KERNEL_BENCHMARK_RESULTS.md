# Kernel Benchmark Results

**Status:** `PENDING` on target **NVIDIA L4 (24 GB)**  
**Generated:** 2026-12-24 (UTC)  
**Machine-readable report:** `my_submission/reports/l4_kernel_benchmark.json`

> **Strict evidence rule:** No kernel benchmark numbers are claimed for NVIDIA L4 because no L4 run has completed. Historical RTX 3050 A Laptop GPU measurements are isolated in Section 3 and labeled clearly as non-L4 historical evidence.

---

## 1. Official Kernel Benchmark Categories (`gdnbench/settings.py`)

| Kernel | Official Timed Shapes | Status (NVIDIA L4) | Baseline (ms) | Submission (ms) | Speedup |
|---|---|---|---|---|---|
| `conv1d_prefill` | `(1, 4096)` | PENDING | Not measured | Not measured | Not measured |
| `conv1d_prefill` | `(4, 2048)` | PENDING | Not measured | Not measured | Not measured |
| `conv1d_prefill` | `(1, 16384)` | PENDING | Not measured | Not measured | Not measured |
| `conv1d_decode` | `B=1` | PENDING | Not measured | Not measured | Not measured |
| `conv1d_decode` | `B=32` | PENDING | Not measured | Not measured | Not measured |
| `conv1d_decode` | `B=256` | PENDING | Not measured | Not measured | Not measured |
| `gdn_prefill` | `(1, 4096)` | PENDING | Not measured | Not measured | Not measured |
| `gdn_prefill` | `(4, 2048)` | PENDING | Not measured | Not measured | Not measured |
| `gdn_prefill` | `(1, 16384)` | PENDING | Not measured | Not measured | Not measured |
| `gdn_decode` | `B=1` | PENDING | Not measured | Not measured | Not measured |
| `gdn_decode` | `B=32` | PENDING | Not measured | Not measured | Not measured |
| `gdn_decode` | `B=256` | PENDING | Not measured | Not measured | Not measured |
| `gated_rmsnorm` | `N=16` | PENDING | Not measured | Not measured | Not measured |
| `gated_rmsnorm` | `N=4096` | PENDING | Not measured | Not measured | Not measured |
| `gated_rmsnorm` | `N=65536` | PENDING | Not measured | Not measured | Not measured |
| `gated_rmsnorm` | `N=262144` | PENDING | Not measured | Not measured | Not measured |

**Timing Methodology:** `gdnbench/kernel_bench.py:time_shape` — 2 warm-up calls, 3 estimate calls, interleaved baseline/submission CUDA-event timing with L2 cache flush and ~1 ms GPU spin to isolate GPU execution time, median of repetitions, correctness re-check during timing, and stale-buffer mutation check afterwards. Score metric: geometric mean of per-shape speedups (40 points in official scoring rubric).

---

## 2. Environment at Benchmark Attempt

- **Host:** Windows 11, CPython 3.13.1
- **PyTorch:** `2.7.0+cpu` (`torch.cuda.is_available() == False`)
- **Triton:** not installed
- **CUDA toolkit (`nvcc`):** not installed
- **Driver-visible GPU (`nvidia-smi`):** NVIDIA GeForce RTX 3050 A Laptop GPU (4094 MiB, SM 8.9, driver 592.82) — **not L4**
- **Model checkpoint:** `Qwen/Qwen3.5-0.8B` present locally (`config.json` + `model.safetensors-00001-of-00001.safetensors`)

---

## 3. Historical Non-L4 Reference Measurements (RTX 3050 A Laptop GPU)

Recorded previously under PyTorch 2.7.1+cu128 / Triton 3.3.1 in `my_submission/score_*_local.json` (**prior to the 2026-12-24 static bug fixes G1/G2/D1/R3/CP3/CD2/CD3**, **not re-run**, **not valid L4 scores**):

| Kernel | Shape | Baseline (ms) | Submission (ms) | Speedup | Historical Geomean |
|---|---|---:|---:|---:|---:|
| `conv1d_prefill` | `1x4096` / `4x2048` / `1x16384` | 24.3696 / 48.6839 / 97.5288 | 0.8842 / 1.7316 / 3.4222 | 27.56× / 28.12× / 28.50× | **28.06×** |
| `conv1d_decode` | `1` / `32` / `256` | 0.0287 / 0.1495 / 1.7879 | 0.0061 / 0.0379 / 0.2796 | 4.67× / 3.95× / 6.40× | **4.90×** |
| `gdn_prefill` | `1x4096` / `4x2048` / `1x16384` | 28.2742 / 53.9525 / 548.5875 | 5.4748 / 11.8149 / 22.5147 | 5.16× / 4.57× / 24.37× | **8.31×** |
| `gdn_decode` | `1` / `32` / `256` | 0.2058 / 2.8877 / 23.2961 | 0.0195 / 0.5898 / 4.7852 | 10.58× / 4.90× / 4.87× | **6.32×** |
| `gated_rmsnorm` | `16` / `4096` / `65536` / `262144` | 0.0686 / 0.1372 / 4.7698 / 19.0853 | 0.0041 / 0.0317 / 0.4403 / 1.6988 | 16.75× / 4.32× / 10.83× / 11.23× | **9.69×** |
