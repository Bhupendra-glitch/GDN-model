#!/usr/bin/env python3
"""Analyze submission-kernel tensor footprints and optionally collect official GPU profiles."""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.l4_pipeline import REPORT_DIR, collect_environment, timestamp_utc, write_json_report


CHUNK = 64
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}
DEFAULT_REPORT = os.path.join(REPORT_DIR, "gpu_memory_analysis.json")


def estimate_gdn_prefill_memory(batch, sequence, heads, head_dim, dtype="bf16", chunk=CHUNK):
    """Estimate explicitly allocated tensor bytes, excluding inputs and allocator overhead."""
    for label, value in (
        ("batch", batch),
        ("sequence", sequence),
        ("heads", heads),
        ("head_dim", head_dim),
        ("chunk", chunk),
    ):
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"dtype must be one of {', '.join(DTYPE_BYTES)}")

    element_bytes = DTYPE_BYTES[dtype]
    n_chunks = (sequence + chunk - 1) // chunk
    padded_sequence = n_chunks * chunk
    bh = batch * heads
    token_elements = bh * padded_sequence * head_dim
    chunk_matrix_elements = bh * n_chunks * chunk * chunk
    state_elements = batch * heads * head_dim * head_dim
    output_elements = batch * sequence * heads * head_dim

    allocations = {
        "q_buf": token_elements * element_bytes,
        "k_buf": token_elements * element_bytes,
        "v_buf": token_elements * element_bytes,
        "gc_buf": bh * padded_sequence * 4,
        "beta_buf": bh * padded_sequence * 4,
        "A_buf": chunk_matrix_elements * 4,
        "Tinv_buf": chunk_matrix_elements * element_bytes,
        "u_buf": token_elements * element_bytes,
        "w_buf": token_elements * element_bytes,
        "h_buf": bh * n_chunks * head_dim * head_dim * element_bytes,
        "vn_buf": token_elements * element_bytes,
        "state_output": state_elements * 4,
        "o_output": output_elements * element_bytes,
    }
    scratch_keys = tuple(key for key in allocations if key not in ("state_output", "o_output"))
    live_phases = {
        "prep_and_kkt": ("q_buf", "k_buf", "v_buf", "gc_buf", "beta_buf", "A_buf"),
        "solve": ("q_buf", "k_buf", "v_buf", "gc_buf", "beta_buf", "A_buf", "Tinv_buf"),
        "uw": ("q_buf", "k_buf", "v_buf", "gc_buf", "beta_buf", "Tinv_buf", "u_buf", "w_buf"),
        "forward_h": ("q_buf", "k_buf", "gc_buf", "u_buf", "w_buf", "h_buf", "vn_buf", "state_output"),
        "forward_o": ("q_buf", "k_buf", "gc_buf", "h_buf", "vn_buf", "state_output", "o_output"),
    }
    phase_live_bytes = {
        phase: sum(allocations[name] for name in names)
        for phase, names in live_phases.items()
    }
    optimized_peak = max(phase_live_bytes.values())
    baseline_peak = sum(allocations.values())
    output_bytes = allocations["state_output"] + allocations["o_output"]
    return {
        "input_shape": {
            "batch": batch,
            "sequence": sequence,
            "heads": heads,
            "head_dim": head_dim,
            "dtype": dtype,
        },
        "chunk": chunk,
        "chunks": n_chunks,
        "padded_sequence": padded_sequence,
        "padding_tokens": padded_sequence - sequence,
        "allocation_bytes": allocations,
        "scratch_bytes": sum(allocations[key] for key in scratch_keys),
        "returned_output_bytes": output_bytes,
        "all_live_tensor_bytes_before_return": baseline_peak,
        "baseline_peak_live_tensor_bytes_estimate": baseline_peak,
        "optimized_peak_live_tensor_bytes_estimate": optimized_peak,
        "optimized_end_live_tensor_bytes": output_bytes,
        "estimated_peak_live_tensor_reduction_bytes": baseline_peak - optimized_peak,
        "estimated_peak_live_tensor_reduction_percent": (
            100.0 * (baseline_peak - optimized_peak) / baseline_peak if baseline_peak else 0.0
        ),
        "optimized_live_bytes_by_phase": phase_live_bytes,
        "accounting_note": (
            "The baseline peak assumes all local scratch references remain alive through forward-O. "
            "The optimized estimate follows the explicit release points, assumes same-stream allocator "
            "reuse, and is not measured VRAM. Both exclude input tensors, allocator fragmentation, "
            "workspace/compiler allocations, and actual read/write traffic."
        ),
    }


def static_kernel_memory_notes():
    return {
        "gdn_prefill": {
            "launches": 6,
            "largest_shape_dependent_buffers": ["h_buf", "A_buf", "Tinv_buf", "q_buf", "k_buf", "v_buf", "u_buf", "w_buf", "vn_buf"],
            "observation": "The optimized wrapper releases scratch references after final same-stream consumers; baseline entry point retains references to return.",
            "safe_experiment": "Compare measured peak allocated/reserved memory and official-reference correctness on CUDA; static live-byte estimates do not establish allocator savings.",
        },
        "gdn_decode": {
            "launches": 1,
            "observation": "Reads and writes each fp32 state tile once, with q/k/gates loaded redundantly across BLOCK_V programs.",
            "safe_experiment": "Use correctness-gated BLOCK_V and warp sweeps; register pressure and redundant q/k reads need device profiling.",
        },
        "conv1d_prefill": {
            "launches": 1,
            "observation": "K=4 fast path reuses a short time window in registers; it allocates output and returned convolution state.",
            "safe_experiment": "Benchmark CHUNK_T and BLOCK_C candidates; avoid increasing tile size without register/spill data.",
        },
        "conv1d_decode": {
            "launches": 1,
            "observation": "K=4 fast path packs state and weights into 64-bit words; state is updated in place.",
            "safe_experiment": "Benchmark channel/batch tiling per official batch shape and retain exact state checks.",
        },
        "gated_rmsnorm": {
            "launches": 1,
            "observation": "Fused reduction and elementwise output use fp32 accumulations and allocate one output tensor.",
            "safe_experiment": "Benchmark row tile and warp configurations; check non-power-of-two dimensions before accepting a candidate.",
        },
    }


def model_config_static_estimates(environment):
    model_info = environment.get("model_weights", {})
    model_dir = model_info.get("path")
    if not model_info.get("config_present") or not model_dir:
        return {
            "status": "UNAVAILABLE",
            "error": model_info.get("error") or "No local model config path was found.",
            "gdn_prefill_benchmark_estimates": [],
        }
    try:
        from gdnbench.config import load_dims
        from gdnbench.settings import BENCH_SHAPES

        dims = load_dims(model_dir)
        return {
            "status": "STATIC_ESTIMATE",
            "source": "Local model config.json; no checkpoint weights or GPU execution required.",
            "model_dimensions": {
                "gdn_heads": dims.lin_heads,
                "gdn_head_dim": dims.lin_dv,
                "conv_dim": dims.conv_dim,
            },
            "gdn_prefill_benchmark_estimates": [
                estimate_gdn_prefill_memory(
                    batch=batch,
                    sequence=sequence,
                    heads=dims.lin_heads,
                    head_dim=dims.lin_dv,
                    dtype="bf16",
                )
                for batch, sequence in BENCH_SHAPES["gdn_prefill"]
            ],
        }
    except Exception as exc:
        return {
            "status": "UNAVAILABLE",
            "error": f"{type(exc).__name__}: {exc}",
            "gdn_prefill_benchmark_estimates": [],
        }


def validate_gpu_context(context):
    """Gate profiling on official checks across all check/benchmark shapes and captured activations."""
    from gdnbench.kernel_bench import BENCH_SHAPES, CHECK_SHAPES, check_case, make_inputs, shape_str
    from scripts.kernel_tuning import SLOT_ORDER

    validation = {}
    for slot in SLOT_ORDER:
        fn = getattr(context["submission"].slots, slot)
        cases = []
        index = 0
        for category, shapes in (("check", CHECK_SHAPES[slot]), ("benchmark", BENCH_SHAPES[slot])):
            for shape in shapes:
                args = make_inputs(slot, shape, context["params"], seed=100 + index)
                try:
                    passed, metrics = check_case(fn, slot, args)
                    cases.append({
                        "case": f"{category}:{shape_str(shape)}",
                        "passed": bool(passed),
                        "metrics": metrics,
                    })
                except Exception as exc:
                    cases.append({
                        "case": f"{category}:{shape_str(shape)}",
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    })
                index += 1
        for real_index, cpu_args in enumerate(context["real_inputs"].get(slot, [])):
            args = tuple(value.cuda() if hasattr(value, "cuda") else value for value in cpu_args)
            try:
                passed, metrics = check_case(fn, slot, args)
                cases.append({
                    "case": f"real_activation:{real_index}",
                    "passed": bool(passed),
                    "metrics": metrics,
                })
            except Exception as exc:
                cases.append({
                    "case": f"real_activation:{real_index}",
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        validation[slot] = {
            "passed": bool(cases) and all(case["passed"] for case in cases),
            "cases": cases,
        }
    return validation


def _gpu_profile(context, validation, quick):
    from gdnbench.kernel_bench import BENCH_SHAPES
    from scripts.kernel_tuning import run_profile

    if not all(item["passed"] for item in validation.values()):
        return {
            "status": "SKIPPED_CORRECTNESS_FAILURE",
            "kernels": {},
            "reason": "At least one official kernel correctness case failed; no profile timing was run.",
        }
    profile = run_profile(context, quick=quick)
    memory_models = []
    for batch, sequence in BENCH_SHAPES["gdn_prefill"]:
        memory_models.append(
            estimate_gdn_prefill_memory(
                batch=batch,
                sequence=sequence,
                heads=context["params"].H,
                head_dim=context["params"].D,
                dtype="bf16",
            )
        )
    return {
        "status": profile["status"],
        "gpu": profile.get("gpu"),
        "kernel_profiles": profile.get("kernels", {}),
        "gdn_prefill_static_allocation_models": memory_models,
        "timing_method": profile.get("timing_method"),
        "memory_method": profile.get("memory_method"),
    }


def build_analysis_report(environment, shape=None, quick=False):
    report = {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "STATIC_ANALYSIS_COMPLETE_GPU_MEASUREMENTS_PENDING",
        "environment": environment,
        "static_analysis": {
            "kernel_notes": static_kernel_memory_notes(),
            "model_config_estimates": model_config_static_estimates(environment),
            "gdn_prefill_allocation_model": (
                estimate_gdn_prefill_memory(**shape) if shape is not None else {
                    "formulas": {
                        "padded_sequence": "ceil(sequence / chunk) * chunk",
                        "token_buffers": "batch * heads * padded_sequence * head_dim * dtype_bytes",
                        "chunk_matrices": "batch * heads * chunks * chunk^2 * dtype_bytes (Tinv); fp32 A is 4 bytes",
                        "output_and_state": "batch * sequence * heads * head_dim * dtype_bytes + batch * heads * head_dim^2 * 4",
                    },
                    "note": "Pass all five --batch/--sequence/--heads/--head-dim/--dtype options for numeric static allocation estimates.",
                }
            ),
            "no_kernel_defaults_changed": True,
            "no_measured_traffic_inferred_from_allocation_sizes": True,
        },
        "gpu_measurements": {
            "status": "PENDING",
            "correctness": {},
            "kernel_profiles": {},
            "end_to_end_latency": None,
            "reason": "No GPU measurements are produced unless CUDA, Triton, and model weights are available.",
        },
        "blockers": environment.get("blockers", []),
    }
    if environment.get("status") == "READY":
        try:
            from scripts.kernel_tuning import load_benchmark_context

            context = load_benchmark_context(ROOT)
            validation = validate_gpu_context(context)
            measurements = _gpu_profile(context, validation, quick=quick)
            report["gpu_measurements"] = {
                **measurements,
                "status": measurements["status"],
                "correctness": validation,
                "end_to_end_latency": {
                    "status": "NOT_MEASURED",
                    "command": "python evaluate.py my_submission --e2e-only --quick",
                },
            }
            report["status"] = measurements["status"]
        except Exception as exc:
            report["status"] = "ERROR"
            report["gpu_measurements"] = {
                "status": "ERROR",
                "correctness": {},
                "kernel_profiles": {},
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    parser.add_argument("--quick", action="store_true", help="Use evaluator quick timing intervals")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--sequence", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--head-dim", type=int)
    parser.add_argument("--dtype", choices=tuple(DTYPE_BYTES), default="bf16")
    args = parser.parse_args(argv)
    provided = (args.batch, args.sequence, args.heads, args.head_dim)
    if any(value is not None for value in provided) and any(value is None for value in provided):
        parser.error("--batch, --sequence, --heads, and --head-dim must be provided together")

    shape = None
    if all(value is not None for value in provided):
        shape = {
            "batch": args.batch,
            "sequence": args.sequence,
            "heads": args.heads,
            "head_dim": args.head_dim,
            "dtype": args.dtype,
        }
    report = build_analysis_report(collect_environment(ROOT), shape=shape, quick=args.quick)
    path = write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"GPU memory analysis saved to {path}")
    return 0 if report["status"] != "ERROR" else 1


if __name__ == "__main__":
    raise SystemExit(main())
