# End-to-End Validation Report

**Status: PENDING — 0 of 14 required development batches executed.**

## Required acceptance criteria

The official development set has 14 batches. The required gates from
`gdnbench/settings.py` are:

- Tie-aware top-1 agreement: **at least 0.98**
- Mean KL divergence: **at most 1e-2**
- Finite logits, valid prefill/decode behavior, and correct KV/recurrent-state
  handling

## Results

The local runner was attempted on 2026-12-20:

```powershell
python scripts/validate_backbone_e2e.py
```

It exited with code 2 because the environment has CPU-only PyTorch and no
Triton. Its refreshed output,
[`reports/backbone_e2e_correctness.json`](reports/backbone_e2e_correctness.json),
records:

| Measure | Result |
|---|---:|
| Expected / tested / passed / failed batches | 14 / 0 / 0 / 0 |
| Top-1 agreement | Not measured |
| Mean KL | Not measured |
| Finite-logit check | Not run |
| Cache/state diagnostics | 0 batches checked |
| E2E timing scenarios | 0 of 4 |

No reference-versus-custom Qwen3.5-0.8B GPU inference was run. Existing
CPU-only synthetic tests exercise model/cache logic, but they are not
full-checkpoint E2E evidence. No score threshold is claimed as passed.

## Environment

The local host is Windows 11 / Python 3.13.1 with PyTorch 2.7.0+cpu, no
Triton, no `nvcc`, and an RTX 3050 A Laptop GPU (4 GiB), not an L4. The
checkpoint is present locally, but the GPU/runtime prerequisites are not.
The configured Modal image uses Python 3.12, CUDA 12.8, PyTorch 2.5.1,
Triton 3.1.0, and `gpu="L4"`; it has not been run.
The authorized Modal preflight attempt built that image, but the platform
rejected L4 execution with
`Please add a payment method to use L4 GPU functions.` No remote E2E process
or GPU allocation occurred.

## Reproduction after L4 authorization

```powershell
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode e2e-validate
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json
```

Proceed only after preflight identifies the L4 and passes its CUDA/Triton
compilation smoke test. The complete validation must test all 14 batches and
meet both numerical thresholds. The full evaluator run also produces the
official score JSON and its four timing scenarios.
