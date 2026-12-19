#!/usr/bin/env python3
"""Compare original and early-release GDN prefill scratch lifetimes on official shapes."""
import argparse
import gc
import importlib
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.l4_pipeline import REPORT_DIR, collect_environment, timestamp_utc, write_json_report


DEFAULT_REPORT = os.path.join(REPORT_DIR, "gdn_prefill_memory_lifetime.json")


def build_pending_report(environment, reason=None):
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PENDING",
        "gpu_execution_status": "PENDING",
        "environment": environment,
        "correctness": {},
        "measurements": [],
        "blockers": environment.get("blockers", []),
        "reason": reason or "A CUDA/Triton runtime and complete model weights are required for A/B measurement.",
    }


def tensor_bytes(value):
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return int(value.numel() * value.element_size())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    return 0


def _measure_memory(fn, args, device, torch):
    from gdnbench.kernel_bench import clone_args

    warm_args = clone_args(args)
    warm_output = fn(*warm_args)
    torch.cuda.synchronize(device)
    del warm_output, warm_args
    gc.collect()
    torch.cuda.empty_cache()

    call_args = clone_args(args)
    torch.cuda.synchronize(device)
    input_bytes = tensor_bytes(call_args)
    starting_allocated = int(torch.cuda.memory_allocated(device))
    starting_reserved = int(torch.cuda.memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    output = fn(*call_args)
    torch.cuda.synchronize(device)

    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    allocated_after_call = int(torch.cuda.memory_allocated(device))
    output_bytes = tensor_bytes(output)
    result = {
        "input_tensor_bytes": input_bytes,
        "returned_output_state_bytes": output_bytes,
        "starting_allocated_bytes": starting_allocated,
        "starting_reserved_bytes": starting_reserved,
        "allocated_after_call_bytes": allocated_after_call,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_extra_allocated_bytes": max(0, peak_allocated - starting_allocated),
        "peak_extra_reserved_bytes": max(0, peak_reserved - starting_reserved),
        "estimated_peak_temporary_bytes": max(
            0, peak_allocated - starting_allocated - output_bytes
        ),
        "temporary_note": (
            "Estimated as peak minus starting allocations and returned tensors; includes any non-output "
            "temporary workspaces and is not an allocator-internal breakdown."
        ),
    }
    del output, call_args
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _run_correctness_checks(context, baseline_fn):
    import torch

    from gdnbench.kernel_bench import (
        BENCH_SHAPES,
        CHECK_SHAPES,
        check_case,
        clone_args,
        make_inputs,
        shape_str,
    )
    from gdnbench.settings import TOLERANCES

    optimized_fn = getattr(context["submission"].slots, "gdn_prefill")
    cases = []
    for category, shapes in (("check", CHECK_SHAPES["gdn_prefill"]), ("benchmark", BENCH_SHAPES["gdn_prefill"])):
        for index, shape in enumerate(shapes):
            args = make_inputs("gdn_prefill", shape, context["params"], seed=100 + index)
            baseline_ok, baseline_metrics = check_case(baseline_fn, "gdn_prefill", args)
            optimized_ok, optimized_metrics = check_case(optimized_fn, "gdn_prefill", args)
            baseline_outputs = baseline_fn(*clone_args(args))
            optimized_outputs = optimized_fn(*clone_args(args))
            torch.cuda.synchronize(context["device"])
            exact_equal = all(
                torch.equal(base, opt)
                for base, opt in zip(baseline_outputs, optimized_outputs)
            )
            del baseline_outputs, optimized_outputs
            cases.append({
                "category": category,
                "shape": shape_str(shape),
                "baseline_passed_official_reference": bool(baseline_ok),
                "optimized_passed_official_reference": bool(optimized_ok),
                "baseline_metrics": baseline_metrics,
                "optimized_metrics": optimized_metrics,
                "baseline_optimized_exact_equal": exact_equal,
                "official_tolerances": TOLERANCES["gdn_prefill"],
            })

    for index, cpu_args in enumerate(context["real_inputs"].get("gdn_prefill", [])):
        args = tuple(value.cuda() if isinstance(value, torch.Tensor) else value for value in cpu_args)
        baseline_ok, baseline_metrics = check_case(baseline_fn, "gdn_prefill", args)
        optimized_ok, optimized_metrics = check_case(optimized_fn, "gdn_prefill", args)
        cases.append({
            "category": "real_activation",
            "shape": str(index),
            "baseline_passed_official_reference": bool(baseline_ok),
            "optimized_passed_official_reference": bool(optimized_ok),
            "baseline_metrics": baseline_metrics,
            "optimized_metrics": optimized_metrics,
            "baseline_optimized_exact_equal": None,
            "official_tolerances": TOLERANCES["gdn_prefill"],
        })

    return {
        "passed": bool(cases) and all(
            case["baseline_passed_official_reference"]
            and case["optimized_passed_official_reference"]
            for case in cases
        ),
        "cases": cases,
    }


def _compare_outputs(baseline, optimized, torch):
    if len(baseline) != len(optimized):
        return False
    return all(
        base.shape == opt.shape
        and base.dtype == opt.dtype
        and base.device == opt.device
        and torch.isfinite(base.float()).all()
        and torch.isfinite(opt.float()).all()
        and torch.equal(base, opt)
        for base, opt in zip(baseline, optimized)
    )


def _latency_ab(baseline_fn, optimized_fn, args, context, quick):
    from gdnbench.timing import interleaved

    timing = interleaved(
        {
            "baseline": lambda _rep: baseline_fn(*args),
            "optimized": lambda _rep: optimized_fn(*args),
        },
        flush=context["flush"],
        spin=context["spin"],
        target_s=0.4 if quick else 1.5,
        min_reps=5 if quick else 10,
    )
    base_ms = timing["baseline"]["median_ms"]
    optimized_ms = timing["optimized"]["median_ms"]
    return {
        "baseline_median_ms": base_ms,
        "optimized_median_ms": optimized_ms,
        "latency_change_ms": optimized_ms - base_ms,
        "latency_change_percent": 100.0 * (optimized_ms - base_ms) / base_ms,
        "speedup": base_ms / optimized_ms,
        "repetitions": timing["baseline"]["reps"],
        "method": "gdnbench.timing.interleaved with CUDA events, L2 flush, and spin",
    }


def _memory_delta(baseline, optimized):
    result = {}
    for metric in ("peak_allocated_bytes", "peak_reserved_bytes"):
        saved = baseline[metric] - optimized[metric]
        result[f"{metric}_saved"] = saved
        result[f"{metric}_saved_mb"] = saved / (1024.0 * 1024.0)
        result[f"{metric}_reduction_percent"] = (
            100.0 * saved / baseline[metric] if baseline[metric] else None
        )
    return result


def run_ab_benchmark(context, baseline_fn, quick=False):
    import torch

    from gdnbench.kernel_bench import BENCH_SHAPES, make_inputs, shape_str

    optimized_fn = getattr(context["submission"].slots, "gdn_prefill")
    validation = _run_correctness_checks(context, baseline_fn)
    if not validation["passed"]:
        return {
            "status": "SKIPPED_CORRECTNESS_FAILURE",
            "correctness": validation,
            "measurements": [],
        }

    shape_results = []
    for shape_index, shape in enumerate(BENCH_SHAPES["gdn_prefill"]):
        args = make_inputs("gdn_prefill", shape, context["params"], seed=9000 + shape_index)
        baseline_outputs = baseline_fn(*args)
        optimized_outputs = optimized_fn(*args)
        torch.cuda.synchronize(context["device"])
        exact_equal = _compare_outputs(baseline_outputs, optimized_outputs, torch)
        del baseline_outputs, optimized_outputs
        if not exact_equal:
            shape_results.append({
                "shape": shape_str(shape),
                "status": "SKIPPED_OUTPUT_MISMATCH",
                "reason": "Baseline and optimized outputs/states were not bitwise equal; correctness checks remain authoritative.",
            })
            continue

        baseline_memory = _measure_memory(baseline_fn, args, context["device"], torch)
        optimized_memory = _measure_memory(optimized_fn, args, context["device"], torch)
        latency = _latency_ab(baseline_fn, optimized_fn, args, context, quick)
        dtype = str(args[0].dtype)
        shape_results.append({
            "shape": shape_str(shape),
            "input_shape": list(args[0].shape),
            "input_dtype": dtype,
            "status": "MEASURED",
            "baseline": baseline_memory,
            "optimized": optimized_memory,
            "memory_delta": _memory_delta(baseline_memory, optimized_memory),
            "latency": latency,
            "baseline_optimized_exact_equal": exact_equal,
        })
        del args
        context["torch"].cuda.empty_cache()

    return {
        "status": "COMPLETED" if all(item["status"] == "MEASURED" for item in shape_results) else "PARTIAL",
        "correctness": validation,
        "measurements": shape_results,
    }


def build_report(environment, quick=False):
    report = build_pending_report(environment)
    report["timing_method"] = "Official interleaved CUDA-event helper; baseline and optimized implementations share input tensors."
    report["memory_method"] = (
        "Warm each implementation, synchronize, release warm-up outputs, empty allocator cache, "
        "reset peak stats, then measure allocated/reserved peaks with inputs held live."
    )
    report["quick"] = quick
    report["baseline_implementation"] = "gdn_prefill_baseline (same kernels/math, original scratch references retained)"
    report["optimized_implementation"] = "gdn_prefill (same kernels/math, consumed scratch references released)"
    if environment.get("status") != "READY":
        return report

    try:
        from scripts.kernel_tuning import load_benchmark_context

        context = load_benchmark_context(ROOT)
        module = importlib.import_module("kernels.gdn_prefill")
        baseline_fn = module.gdn_prefill_baseline
        result = run_ab_benchmark(context, baseline_fn, quick=quick)
        report.update(result)
        report["gpu_execution_status"] = result["status"]
        report["status"] = result["status"]
    except Exception as exc:
        report["status"] = "ERROR"
        report["gpu_execution_status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    parser.add_argument("--quick", action="store_true", help="Use shorter evaluator timing intervals")
    args = parser.parse_args(argv)
    report = build_report(collect_environment(ROOT), quick=args.quick)
    path = write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"GDN prefill memory lifetime report saved to {path}")
    return 0 if report["status"] in ("PENDING", "COMPLETED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
