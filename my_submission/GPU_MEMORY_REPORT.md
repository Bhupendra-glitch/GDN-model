# GPU Memory Measurement and Optimization Report

**Status: PENDING — baseline/custom GPU memory A/B was not measured.**

## Current implementation

The GDN prefill implementation releases Python references to scratch buffers
after their final same-stream consumers. `gdn_prefill_baseline` retains the
original references for an A/B comparison. Kernel math, six launches, and
launch parameters are unchanged. This source change is not proof of allocator
reuse or reduced peak VRAM.

## Measurement result

The local A/B command was run on 2026-12-20:

```powershell
python scripts/benchmark_gdn_memory_lifetime.py
```

It returned exit code 0 after writing a `PENDING` report, because the command
correctly skipped GPU work when prerequisites were missing. See
[`reports/gdn_prefill_memory_lifetime.json`](reports/gdn_prefill_memory_lifetime.json).

| Measurement | Result |
|---|---:|
| Shapes measured | 0 |
| Baseline peak allocated/reserved VRAM | Not measured |
| Custom peak allocated/reserved VRAM | Not measured |
| Memory savings | Not measured |
| Baseline/custom latency comparison | Not measured |
| GPU correctness gate | Not run |

No estimated byte reduction is presented as a measured result. The host has
CPU-only PyTorch, no Triton or `nvcc`, and an RTX 3050 A Laptop GPU rather than
the target L4. The checkpoint is available, but this does not remove the GPU
blocker. An authorized Modal attempt built the configured image but failed
before the L4 function started because Modal reported
`Please add a payment method to use L4 GPU functions.` No GPU memory test ran.

## Measurement method and next step

The existing A/B runner warms each implementation, synchronizes, resets CUDA
peak statistics, and records allocated/reserved peaks with inputs held live.
It checks official GDN-prefill correctness first and uses the evaluator's
interleaved CUDA-event timing. After L4 preflight and kernel validation pass,
run:

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode benchmark
modal run my_submission/modal_eval.py --mode memory
```

`memory` now dispatches the existing correctness-gated A/B script to the
configured Modal L4 and saves its report under `my_submission/reports/`.
Any optimization must be followed by the affected correctness tests and
before/after latency and peak-memory measurements. Run the full evaluator
separately after all correctness gates pass:

```powershell
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json
```
