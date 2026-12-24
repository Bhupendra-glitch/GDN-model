# End-to-End Benchmark Results

**Status:** `PENDING` on target **NVIDIA L4 (24 GB)**  
**Generated:** 2026-12-24 (UTC)  
**Machine-readable reports:**
- Official E2E correctness: `my_submission/reports/backbone_e2e_correctness.json`
- Supplemental 3-scenario runner: `my_submission/reports/extra_e2e_benchmark.json`

---

## 1. Scenario Reconciliation

`gdnbench/settings.py` and `GDN_Kernel_Challenge.pdf` §8 define **4 official E2E scenarios**. The mission specification lists **5 E2E scenarios** (adding `prefill_b8_t4096`, `decode_b1_ctx4096`, and `decode_b64_ctx1024`, replacing `decode_b1_ctx512` and `decode_b32_ctx256`).

Per challenge rule 5, `gdnbench/settings.py` was **not modified**. The 3 additional scenarios are implemented in a separate readiness-gated script (`scripts/benchmark_extra_e2e.py`).

---

## 2. Official E2E Correctness Gate (`data/dev_test_set.json`)

- **Required:** tie-aware `top-1 >= 0.98`, `mean KL <= 1e-2`, finite logits across all **14 batches / 1,712 positions**.
- **Target L4 Status:** `PENDING` (0/14 batches executed on L4).
- **CPU Reference-Slot Integration Check (NOT Triton GPU E2E):** `CustomGDNModel` vs `Qwen35` loaded with the real `Qwen/Qwen3.5-0.8B` checkpoint (320 text-model weight tensors, 18 GDN + 6 full-attention layers) on `data/dev_test_set.json` batch 0 (`B=1, T=1` prefill + 3 decode steps) using `baseline_slots()`:
  - Prefill logits: bitwise equal (`torch.equal == True`), shape `(1, 248320)`, `bf16`, finite.
  - Decode 3 steps: bitwise equal (`True`), `cache.length == 4`, `cache.max_len == 25`.

---

## 3. Official Evaluator E2E Timing Scenarios (40 points in official rubric)

| Scenario | Source | Baseline (ms) | Submission (ms) | Speedup | Peak VRAM (B/S) | Status |
|---|---|---|---|---|---|---|
| `prefill_b1_t4096` | `gdnbench/settings.py` | Not measured | Not measured | Not measured | Not measured | PENDING |
| `prefill_b8_t512` | `gdnbench/settings.py` | Not measured | Not measured | Not measured | Not measured | PENDING |
| `decode_b1_ctx512` | `gdnbench/settings.py` | Not measured | Not measured | Not measured | Not measured | PENDING |
| `decode_b32_ctx256` | `gdnbench/settings.py` | Not measured | Not measured | Not measured | Not measured | PENDING |

---

## 4. Supplemental Prompt-Requested E2E Scenarios (`scripts/benchmark_extra_e2e.py`)

| Scenario | Source | Baseline (ms) | Submission (ms) | Speedup | Peak VRAM (B/S) | Status |
|---|---|---|---|---|---|---|
| `prefill_b8_t4096` | Prompt plan | Not measured | Not measured | Not measured | Not measured | PENDING |
| `decode_b1_ctx4096` | Prompt plan | Not measured | Not measured | Not measured | Not measured | PENDING |
| `decode_b64_ctx1024` | Prompt plan | Not measured | Not measured | Not measured | Not measured | PENDING |

---

## 5. Historical Non-L4 Baseline Reference (RTX 3050 A Laptop GPU)

`my_submission/baseline_e2e_local.json` recorded a baseline-vs-baseline sanity run only (note `decode_b32_ctx256` suffered 4 GB VRAM paging):
- `prefill_b1_t4096`: `1913.26 ms`
- `prefill_b8_t512`: `1524.17 ms`
- `decode_b1_ctx512`: `39.99 ms/step`
- `decode_b32_ctx256`: `102.78 ms/step` (second candidate paged at `179.30 ms/step`)

No custom Triton E2E timing exists on either RTX 3050 or L4.
