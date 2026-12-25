# GDN-Model — Phase 7 Submission Package

This folder contains the Phase 7 final-submission preparation artifacts for **GDN-Model** (`Bhupendra-glitch/GDN-model`).

## Contents

- `FINAL_PROJECT_STATUS.md` — evidence-based completion/status table, blockers, risks.
- `REPRODUCTION_GUIDE.md` — actual setup/validation/benchmark commands and expected outputs.
- `GDN_Model_Final_Presentation.pptx` — final technical presentation (15 slides).
- `kernel_reports/` — six one-page technical PDFs:
  - `conv1d_prefill_report.pdf`
  - `conv1d_decode_report.pdf`
  - `gdn_prefill_report.pdf`
  - `gdn_decode_report.pdf`
  - `gated_rmsnorm_report.pdf`
  - `custom_backbone_report.pdf`
- `diagrams/` — architecture/workflow diagrams (Mermaid `.mmd` + exported `.png`/`.pdf`):
  - `overall_architecture.*`
  - `execution_flow.*`
  - `gdn_prefill.*`
  - `gdn_decode.*`
  - `backbone_integration.*`
  - `benchmark_pipeline.*`

## Evidence rule

No NVIDIA L4 correctness, E2E, speedup, or measured VRAM results are fabricated. Target-GPU (NVIDIA L4) validation/benchmarking is **PENDING/BLOCKED** in the recorded environment (CPU-only PyTorch, no Triton/`nvcc`; RTX 3050 detected; Modal L4 preflight previously blocked by payment method). Historical RTX 3050 numbers and static memory estimates are labeled as non-L4 / non-measured.
