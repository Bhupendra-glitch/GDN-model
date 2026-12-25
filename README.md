# GDN-Model: GPU-Optimized Qwen3.5-0.8B

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20required-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-GPU%20kernels-7d4cdb.svg)](https://triton-lang.org/)
[![GPU](https://img.shields.io/badge/Target-NVIDIA%20L4-76b900.svg)](https://www.nvidia.com/en-us/data-center/l4/)

**GDN-Model** is an experimental GPU-kernel optimization project for the **Qwen3.5-0.8B** inference pipeline. It implements custom Triton kernels for the five Gated DeltaNet (GDN) operations used by the model and explores a custom end-to-end backbone, GPU memory behavior, correctness validation, and performance benchmarking.

> **Validation status:** The custom kernel and backbone implementations are present in the repository, but the latest project report records the target-GPU validation as blocked. No NVIDIA L4 kernel-correctness pass, full end-to-end pass, official L4 benchmark result, or measured GPU-memory improvement is currently claimed. See [Final Project Completion Report](my_submission/FINAL_PROJECT_COMPLETION_REPORT.md).

---

## GPU memory optimization status

The project already includes a GDN prefill scratch-lifetime optimization and an A/B runner:

- `my_submission/kernels/gdn_prefill.py` retains `gdn_prefill_baseline` and releases intermediate references after their final same-stream consumers in `gdn_prefill`.
- `scripts/benchmark_gdn_memory_lifetime.py` is the correctness-gated baseline-versus-optimized memory experiment.
- `scripts/analyze_gpu_memory.py` calculates source-level tensor allocation/lifetime estimates; these are not measurements of physical VRAM.
- `scripts/optimize_gdn_memory.py` explores correctness-gated launch candidates without changing production launch defaults.

For the current model dimensions (16 GDN heads, head dimension 128), bf16 precision, and chunk size 64, static analysis estimates:

| Workload | Baseline static estimate | Early-release static estimate | Estimated live-tensor difference |
|---|---:|---:|---:|
| B=1, T=4096 | 169.48 MiB | 113.30 MiB | 56.25 MiB (33.19%) |
| B=4, T=2048 | 340.95 MiB | 228.50 MiB | 112.50 MiB (32.99%) |
| B=1, T=16384 | 675.00 MiB | 450.00 MiB | 225.00 MiB (33.33%) |

**These are static tensor-lifetime estimates, not measured VRAM reduction.** They exclude input tensors, allocator fragmentation, compiler/workspace allocations, and other model memory. The checked-in baseline and optimized A/B reports contain no runtime measurements; peak allocated/reserved memory, latency, throughput, and reduction fields are null or empty. See [GPU memory optimization report](my_submission/GPU_MEMORY_OPTIMIZATION_REPORT.md), [memory comparison](my_submission/reports/gpu_memory_comparison.md), [baseline JSON](my_submission/reports/gpu_memory_baseline.json), and [optimized JSON](my_submission/reports/gpu_memory_optimized.json).

The latest recorded environment had an RTX 3050 A Laptop GPU visible to NVIDIA-SMI but CPU-only PyTorch (2.7.0+cpu), no Triton, and no `nvcc`. The recorded Modal L4 preflight was rejected before GPU allocation because a payment method was not configured. Therefore, L4 correctness, measured memory improvement, latency, and throughput remain **PENDING/BLOCKED**. Do not present the static percentages as measured GPU results.

### Reproduce memory A/B on an authorized L4

After configuring a CUDA-enabled environment with compatible PyTorch, Triton, and the model checkpoint, verify readiness first:

```bash
python scripts/l4_preflight.py
```

Then run the correctness-gated A/B:

```bash
python scripts/benchmark_gdn_memory_lifetime.py
```

For Modal:

```bash
modal run my_submission/modal_eval.py --mode preflight
modal run my_submission/modal_eval.py --mode memory
```

Only report measured peak-memory reduction after both implementations pass the same correctness cases and actual CUDA measurements are recorded with identical inputs, shapes, dtype, warm-up, and allocator conditions.

---

## Table of contents

- [Project overview](#project-overview)
- [What is implemented](#what-is-implemented)
- [Architecture](#architecture)
- [Kernel implementations](#kernel-implementations)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run the evaluation](#run-the-evaluation)
- [Validation and benchmarking](#validation-and-benchmarking)
- [NVIDIA L4 workflow](#nvidia-l4-workflow)
- [Current status and known limitations](#current-status-and-known-limitations)
- [Reports and experiment notes](#reports-and-experiment-notes)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)

## Project overview

Gated DeltaNet combines convolutional preprocessing with a recurrent, gated delta-rule state update. In this repository, the reference model pipeline exposes five replaceable operations:

| Kernel | Role |
|---|---|
| `conv1d_prefill` | Processes a prompt and creates convolution state. |
| `conv1d_decode` | Processes one decode token and updates convolution state in place. |
| `gdn_prefill` | Processes prompt tokens using the chunked Gated DeltaNet computation and creates recurrent state. |
| `gdn_decode` | Performs a single recurrent decode step and updates the fp32 state in place. |
| `gated_rmsnorm` | Applies gated RMS normalization to the GDN output. |

The project has two optimization levels:

1. **Kernel level:** replace individual reference operations with custom Triton GPU kernels while preserving their interfaces, output contracts, state semantics, and numerical tolerances.
2. **Backbone level:** provide a custom `Backbone` implementation to optimize the complete model execution path, including prefill/decode orchestration and cache handling.

The benchmark harness compares candidate implementations with the repository's reference implementation. It checks correctness before treating performance measurements as meaningful.

## What is implemented

- Five custom Triton kernel modules under `my_submission/kernels/`.
- A submission entry point in `my_submission/solution.py`.
- A custom GDN model/backbone integration through `my_submission/custom_gdn_prefill.py`.
- Reference kernel implementations and a Qwen3.5-0.8B model pipeline.
- Kernel-level and end-to-end evaluation harnesses.
- Dedicated scripts for L4 preflight, kernel validation, backbone validation, benchmarking, profiling, autotuning, and memory analysis.
- Test coverage for CPU-compatible logic, reporting, and mocked cache/backbone behavior.
- Technical reports documenting implementation details, test evidence, and outstanding GPU-validation blockers.

## Architecture

```mermaid
flowchart TD
    A[Input token IDs] --> B[Qwen3.5-0.8B backbone]
    B --> C{Execution phase}
    C -->|Prompt| D[Prefill]
    C -->|One token| E[Decode]
    D --> F[Conv1D Prefill]
    F --> G[GDN Prefill]
    E --> H[Conv1D Decode]
    H --> I[GDN Decode]
    G --> J[Gated RMSNorm]
    I --> J
    J --> K[Model output projection]
    K --> L[Next-token logits]
    G --> M[Convolution and recurrent state]
    I --> M
```

The surrounding model pipeline handles projections, attention layers, normalization, rotary embeddings, and the language-model head. The five custom slots accelerate the GDN-specific operations. During decode, convolution and recurrent state are updated in place so subsequent tokens can reuse the state.

### Prefill and decode

- **Prefill** processes a prompt tensor shaped `[B, T]` and initializes the state needed for subsequent decoding.
- **Decode** processes one token per sequence at a time and updates the convolution, GDN recurrent, and attention cache state.

The custom backbone is intended to preserve the expected `prefill(input_ids, max_len)` and `decode(input_ids)` behavior of the evaluator's backbone interface.

## Kernel implementations

The current submission imports the implementations from `my_submission/kernels/`.

| Kernel | Source | Implementation focus |
|---|---|---|
| Conv1D Prefill | [conv1d_prefill.py](my_submission/kernels/conv1d_prefill.py) | Causal convolution, SiLU activation, prompt processing, and final convolution-state creation. |
| Conv1D Decode | [conv1d_decode.py](my_submission/kernels/conv1d_decode.py) | Single-token convolution and in-place state update. |
| GDN Prefill | [gdn_prefill.py](my_submission/kernels/gdn_prefill.py) | Chunked delta-rule computation, intermediate transforms, and recurrent-state construction. |
| GDN Decode | [gdn_decode.py](my_submission/kernels/gdn_decode.py) | Fused recurrent update and readout for one decode step. |
| Gated RMSNorm | [gated_rmsnorm.py](my_submission/kernels/gated_rmsnorm.py) | Gated SiLU, RMS reduction, weight application, and output conversion. |

The interfaces and state contracts are defined by the reference implementation and challenge specification. Do not change the evaluator's reference code, shapes, or tolerances to make a custom implementation appear correct.

## Repository structure

```text
GDN-model/
├── CODEBASE.md                       # Detailed guide to the model and evaluation harness
├── GDN_Kernel_Challenge.pdf           # Challenge specification
├── requirements.txt                  # Python dependencies
├── evaluate.py                       # Kernel and end-to-end evaluator
├── profile_slots.py                  # Profile time spent in the five reference slots
├── gdnbench/
│   ├── model.py                       # Qwen3.5 model pipeline
│   ├── backbone.py                    # Backbone interface and reference backbone
│   ├── reference.py                   # Correctness reference kernels
│   ├── slots.py                       # Submission slot loading
│   ├── kernel_bench.py                # Kernel correctness and timing
│   ├── e2e_bench.py                   # End-to-end correctness and timing
│   ├── timing.py                      # CUDA timing utilities
│   ├── settings.py                    # Evaluation shapes and tolerances
│   ├── weights.py                     # Model weight loading
│   └── cuda.py                         # Optional CUDA C++ integration
├── submission_template/
│   └── solution.py                    # Starter submission implementation
├── examples/
│   ├── triton_conv_decode/             # Triton example
│   └── cuda_rmsnorm/                   # CUDA C++ example
├── data/
│   ├── dev_test_set.json               # Development correctness set
│   ├── eval_tokens.json                # Evaluation token IDs
│   └── eval_text.txt                   # Evaluation text
├── scripts/
│   ├── l4_preflight.py                 # Target GPU/environment preflight
│   ├── validate_l4_kernels.py          # Kernel correctness validation
│   ├── validate_backbone_e2e.py        # End-to-end/backbone validation
│   ├── benchmark_l4_kernels.py         # Kernel benchmark runner
│   ├── benchmark_gdn_memory_lifetime.py# GDN prefill memory A/B runner
│   ├── profile_triton_kernels.py       # Kernel profiling
│   ├── autotune_kernels.py             # Correctness-gated tuning
│   └── analyze_gpu_memory.py           # Static memory analysis
├── tests/                              # Unit and regression tests
└── my_submission/
    ├── solution.py                     # Custom kernel and Backbone entry point
    ├── custom_gdn_prefill.py            # Custom model integration
    ├── kernels/                        # Five Triton kernel implementations
    ├── modal_eval.py                   # Optional Modal NVIDIA L4 runner
    └── reports/                        # Machine-readable validation/benchmark reports
```

## Requirements

- Python environment compatible with the installed CUDA-enabled PyTorch build.
- NVIDIA GPU and compatible NVIDIA driver.
- CUDA-enabled PyTorch.
- Triton compatible with the selected PyTorch/runtime combination.
- `safetensors` and `huggingface_hub`.
- Qwen3.5-0.8B model checkpoint.
- CUDA toolkit/`nvcc` only if you intend to build or use CUDA C++ kernels.

The repository's Modal runner pins a Linux environment with Python 3.12, CUDA 12.8, PyTorch 2.5.1, and Triton 3.1.0, and requests an NVIDIA L4 GPU.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Bhupendra-glitch/GDN-model.git
cd GDN-model
```

### 2. Create and activate a virtual environment

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install a CUDA-enabled PyTorch build appropriate for your GPU and driver first, following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the repository requirements:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify the GPU runtime and Triton:

```bash
python -c "import torch, triton; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Unavailable'); print('Triton:', triton.__version__)"
```

Do not proceed with GPU evaluation unless CUDA is available and the intended GPU is detected.

### 4. Download the model checkpoint

The model loader uses the Hugging Face cache by default. Download the checkpoint:

```bash
huggingface-cli download Qwen/Qwen3.5-0.8B
```

Or point the project to a local checkpoint directory:

Linux/macOS:

```bash
export GDN_MODEL_PATH=/path/to/Qwen3.5-0.8B
```

Windows PowerShell:

```powershell
$env:GDN_MODEL_PATH = "D:\models\Qwen3.5-0.8B"
```

### 5. Run a preflight check

```bash
python scripts/l4_preflight.py
```

For the target L4 workflow, continue only when the report confirms that the expected NVIDIA L4, CUDA-enabled PyTorch, Triton, and checkpoint are available.

## Run the evaluation

### Baseline sanity check

Run the reference implementation against itself. Expected speedups should be approximately `1.0x`:

```bash
python evaluate.py --baseline
```

### Evaluate the custom submission

Run kernel and end-to-end evaluation:

```bash
python evaluate.py my_submission --quick
```

Run only selected kernels:

```bash
python evaluate.py my_submission --slots gated_rmsnorm --kernels-only --quick
python evaluate.py my_submission --slots conv1d_decode,gdn_decode --kernels-only --quick
```

Run kernel-only or end-to-end-only evaluation:

```bash
python evaluate.py my_submission --kernels-only
python evaluate.py my_submission --e2e-only --quick
```

The evaluator writes a JSON score report under the submission directory by default. Use `--out` to choose a different path.

### Profile the reference pipeline

```bash
python profile_slots.py
python profile_slots.py my_submission
```

This measures the timing contribution of the five slot operations in the reference pipeline. It helps identify where kernel work may affect total inference time.

## Validation and benchmarking

The repository includes dedicated runners in `scripts/` to separate readiness checks, correctness validation, performance measurement, and memory experiments.

### Recommended order

Run in this order, stopping when a prerequisite fails:

```bash
# 1. Check the GPU, CUDA/PyTorch, Triton and model prerequisites
python scripts/l4_preflight.py

# 2. Validate each custom kernel against the reference implementation
python scripts/validate_l4_kernels.py

# 3. Validate the custom backbone on the development set
python scripts/validate_backbone_e2e.py

# 4. Benchmark kernels after correctness passes
python scripts/benchmark_l4_kernels.py

# 5. Measure GDN prefill memory lifetime (correctness-gated A/B)
python scripts/benchmark_gdn_memory_lifetime.py

# 6. Run the combined evaluator
python evaluate.py my_submission --quick
```

For final performance comparisons, use the full benchmark mode rather than `--quick`. The quick mode is intended for development and has fewer repetitions.

### What the evaluation checks

- Kernel outputs against the fp32 reference implementation and configured error tolerances.
- Required tensor shapes and dtypes.
- In-place updates to convolution and recurrent state.
- Preservation of input tensors that must not be mutated.
- End-to-end next-token agreement and KL divergence.
- Prefill and iterative decode behavior.
- Per-kernel and end-to-end latency/speedup.

The current evaluator defines four end-to-end timing scenarios:

| Scenario | Workload |
|---|---|
| `prefill_b1_t4096` | Batch 1, prompt length 4096 |
| `prefill_b8_t512` | Batch 8, prompt length 512 |
| `decode_b1_ctx512` | Batch 1, context 512, decode steps |
| `decode_b32_ctx256` | Batch 32, context 256, decode steps |

The development correctness dataset contains 14 batches. Passing the development set is not proof of hidden-test compatibility.

## NVIDIA L4 workflow

An optional Modal runner is provided at `my_submission/modal_eval.py`. It configures a CUDA 12.8 image, Python 3.12, PyTorch 2.5.1, Triton 3.1.0, a persistent checkpoint volume, and an NVIDIA L4 GPU request.

After configuring Modal and explicitly enabling/authorizing any required paid GPU use, start with preflight:

```bash
modal run my_submission/modal_eval.py --mode preflight
```

Then, only after the remote environment reports ready:

```bash
modal run my_submission/modal_eval.py --mode validate
modal run my_submission/modal_eval.py --mode e2e-validate
modal run my_submission/modal_eval.py --mode benchmark
modal run my_submission/modal_eval.py --mode memory
modal run my_submission/modal_eval.py --mode eval --out my_submission/score_l4.json
```

The Modal workflow is optional. A configuration that requests an L4 does not itself demonstrate that an L4 job ran or passed.

## Current status and known limitations

The latest checked-in completion report records the project as **not submission-ready** for the target L4 evaluation. The source implementations and tooling are present, but the required GPU evidence is incomplete.

| Area | Current evidence/status |
|---|---|
| Five Triton kernel modules | Implemented in source; GPU correctness remains pending. |
| Custom backbone integration | Implemented in source; GPU end-to-end correctness remains pending. |
| CPU-compatible tests | Test suite reports passing CPU/mock tests, with GPU-only tests skipped in the recorded run. |
| CUDA/Triton execution | Blocked in the recorded local environment: CPU-only PyTorch and missing Triton/`nvcc`. |
| NVIDIA L4 execution | Not completed; the recorded Modal attempt was rejected before GPU execution because a payment method was required. |
| End-to-end development validation | Pending; latest report records 0 of 14 batches tested. |
| L4 benchmark scenarios | Not measured. |
| GPU-memory A/B measurements | Not measured; static tensor-lifetime estimates are not measured VRAM. |
| Hidden challenge tests | Not available / not run. |

**Important:** Historical RTX 3050 measurements, static memory estimates, source inspection, and CPU mock tests must not be presented as NVIDIA L4 correctness or benchmark results. Update this section only when new test reports provide actual execution evidence.

## Reports and experiment notes

Technical documentation and reports are kept in `my_submission/`:

- [Final project completion report](my_submission/FINAL_PROJECT_COMPLETION_REPORT.md)
- [Final L4 validation report](my_submission/FINAL_L4_VALIDATION_REPORT.md)
- [Backbone E2E validation report](my_submission/BACKBONE_E2E_VALIDATION_REPORT.md)
- [GPU correctness report](my_submission/GPU_CORRECTNESS_REPORT.md)
- [Kernel correctness report](my_submission/KERNEL_CORRECTNESS_REPORT.md)
- [L4 benchmark report](my_submission/L4_BENCHMARK_REPORT.md)
- [GPU memory optimization report](my_submission/GPU_MEMORY_OPTIMIZATION_REPORT.md)
- [Hidden-test readiness report](my_submission/reports/hidden_test_readiness.md)
- [Detailed codebase guide](CODEBASE.md)

Phase 7 submission-preparation artifacts (one-page kernel PDFs, architecture diagrams, final presentation, reproduction/status docs) are organized under:

- [Submission package index](reports/submission/README_SUBMISSION.md)
- [Final project status](reports/submission/FINAL_PROJECT_STATUS.md)
- [Submission reproduction guide](reports/submission/REPRODUCTION_GUIDE.md)
- [Final presentation](reports/submission/GDN_Model_Final_Presentation.pptx)
- [Kernel reports](reports/submission/kernel_reports/)
- [Architecture diagrams](reports/submission/diagrams/)

Read the reports before quoting performance numbers or claiming completion. Some historical notes describe prior experiments; use dated machine-readable reports to determine what was actually run and on which hardware.

## Contributing

Contributions are welcome, especially in the following areas:

- Reproducing custom-kernel correctness on a supported CUDA GPU.
- Running the full NVIDIA L4 validation workflow.
- Profiling Triton kernels and identifying verified bottlenecks.
- Testing boundary conditions across batch sizes, prompt lengths, and decode steps.
- Measuring actual allocated/reserved GPU memory before and after optimizations.
- Improving documentation, test coverage, and reproducibility.

Suggested workflow:

1. Open an issue describing the proposed change and expected behavior.
2. Keep changes isolated and preserve the evaluator's interface.
3. Run CPU-compatible tests and static checks.
4. Run GPU correctness tests before performance tuning.
5. Include hardware, software versions, exact commands, and generated reports with benchmark claims.

## License

No root-level license file was identified when this README was prepared. Check the repository's license terms before reusing or redistributing code.

## Author

**Bhupendra Kumar Sahu**

- GitHub: [@Bhupendra-glitch](https://github.com/Bhupendra-glitch)
- Repository: [GDN-model](https://github.com/Bhupendra-glitch/GDN-model)
