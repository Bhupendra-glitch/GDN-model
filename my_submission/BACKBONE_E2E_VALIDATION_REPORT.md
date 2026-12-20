# Backbone E2E Correctness Validation

## Status

**PENDING — no GPU E2E batches have run.** The latest machine-readable result is [backbone_e2e_correctness.json](reports/backbone_e2e_correctness.json): 0 of 14 batches tested. NVIDIA-SMI detects an RTX 3050 A Laptop GPU, but installed PyTorch is CPU-only, Triton and `nvcc` are unavailable, and the GPU is not an L4. The missing model shard is downloaded and all 488 tensors were read on CPU. No L4 results are claimed.

## Coverage

The runner loads the official `SlotBackbone` with `baseline_slots` and the submission's `Backbone` using cloned, identical weights. Its default input is the complete 14-batch `data/dev_test_set.json`. It compares prefill logits and each of the evaluator's teacher-forced `D - 1` decode steps using `gdnbench.e2e_bench._compare`.

The reported gate is unchanged from the official evaluator: tie-aware top-1 agreement must be at least `0.98`, mean KL(base || custom) must be at most `1e-2`, and custom logits must be finite. It also reports strict top-1, maximum absolute/relative logit error, and per-sequence-position diagnostics.

Cache checks cover initialization and reset across batches, batch/length metadata, GDN convolution and recurrent-state tensors, attention K/V layout and writes, cache storage stability during repeated decode, finite values, and zeroed unused K/V capacity. These diagnostics do not replace the official logit thresholds.

## Local regression status

`python -m unittest discover -s tests -v` ran **45 tests: 44 passed, 1 GPU-only test skipped**. CPU mock Backbones and small synthetic CPU reference/custom model cases validate runner logic only; they are **not** real-checkpoint or GPU E2E results.

## Commands

From the repository root, on a compatible CUDA/Triton environment with complete model weights:

```powershell
python scripts/validate_backbone_e2e.py
python evaluate.py my_submission --e2e-only --quick
```

The first command adds cache diagnostics and per-position error reporting. The second runs the official evaluator's E2E correctness path. On Modal, only after explicitly authorizing an L4 job:

```powershell
modal run my_submission/modal_eval.py --mode e2e-validate
```

The Modal command saves `backbone_e2e_correctness.json` under `my_submission/reports/`; a non-zero validation exit is propagated after the report is saved.
