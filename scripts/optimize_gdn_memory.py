#!/usr/bin/env python3
"""Run correctness-gated, report-only GDN launch experiments with official timing and memory helpers."""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.analyze_gpu_memory import estimate_gdn_prefill_memory
from scripts.l4_pipeline import REPORT_DIR, collect_environment, timestamp_utc, write_json_report

DEFAULT_OUT = os.path.join(REPORT_DIR, "gdn_memory_optimization.json")


EXPERIMENT_HYPOTHESES = [
    {
        "name": "release-consumed-prefill-scratch",
        "hypothesis": "Drop references to prefill intermediates after their final same-stream consumers to reduce peak live allocations.",
        "risk": "CUDA ordering, exact output/state equivalence, and actual allocator savings still require GPU validation.",
        "status": "IMPLEMENTED_PENDING_GPU_VALIDATION",
        "implementation": "kernels.gdn_prefill.gdn_prefill; baseline retained as gdn_prefill_baseline",
        "benchmark": "scripts/benchmark_gdn_memory_lifetime.py",
    },
    {
        "name": "fuse-prefill-prep-and-kkt",
        "hypothesis": "A chunk-local prep+KKT launch could avoid a launch and rereading K/gc/beta from global memory.",
        "risk": "Larger per-program working set may increase register/shared-memory pressure or reduce occupancy; numerical parity and spills require device measurement.",
        "status": "NOT_IMPLEMENTED",
    },
    {
        "name": "forward-h-and-forward-o-tiling",
        "hypothesis": "GDN forward BLOCK_V and warp sweeps may alter state tile reuse, occupancy, and register pressure.",
        "risk": "Every candidate must pass official CHECK_SHAPES, benchmark shapes, and real activations before timing.",
        "status": "CANDIDATES_DEFINED_IN_EXISTING_TUNER",
    },
    {
        "name": "decode-value-tile-sweep",
        "hypothesis": "Different BLOCK_V/warp choices may improve small-batch utilization without changing recurrent math.",
        "risk": "q/k and gate loads are repeated per value tile; device profile is required to determine whether wider tiles help.",
        "status": "CANDIDATES_DEFINED_IN_EXISTING_TUNER",
    },
]


def select_fastest_correct_candidate(candidates):
    eligible = [
        item for item in candidates
        if item.get("correctness_passed") is True
        and "timing" in item
        and "error" not in item
    ]
    return min(eligible, key=lambda item: item["timing"]["custom_median_ms"]) if eligible else None


def run_gdn_experiments(context, quick=False):
    from gdnbench.kernel_bench import BENCH_SHAPES, make_inputs, shape_str
    from scripts.kernel_tuning import (
        _candidate_shape_cases,
        _latency_and_memory,
        candidate_configurations,
        candidate_correctness_passed,
        apply_launch_overrides,
        measure_first_call,
    )

    all_results = {}
    for slot in ("gdn_prefill", "gdn_decode"):
        fn = getattr(context["submission"].slots, slot)
        baseline_fn = getattr(context["base_slots"], slot)
        shape_results = []
        for shape_index, shape in enumerate(BENCH_SHAPES[slot]):
            candidate_results = []
            candidates = candidate_configurations(slot, shape, context["params"])
            for candidate in candidates:
                overrides = candidate["launch_overrides"]
                result = {
                    "candidate": candidate["name"],
                    "launch_overrides": overrides,
                    "correctness_passed": False,
                }
                try:
                    result["correctness_cases"] = _candidate_shape_cases(
                        slot,
                        fn,
                        shape,
                        context["params"],
                        context["real_inputs"],
                        overrides,
                    )
                    result["correctness_passed"] = candidate_correctness_passed(
                        result["correctness_cases"]
                    )
                    if not result["correctness_passed"]:
                        result["rejected_reason"] = "Official candidate correctness check failed; timing skipped."
                        candidate_results.append(result)
                        continue

                    args = make_inputs(slot, shape, context["params"], seed=6000 + shape_index)
                    with apply_launch_overrides(slot, overrides):
                        result["cold_warm_call"] = measure_first_call(fn, args)
                        measured = _latency_and_memory(
                            slot,
                            fn,
                            baseline_fn,
                            shape,
                            context["params"],
                            context,
                            quick,
                            seed=7000 + shape_index,
                        )
                    result.update(measured)
                    if slot == "gdn_prefill":
                        batch, sequence = shape
                        result["static_allocation_model"] = estimate_gdn_prefill_memory(
                            batch=batch,
                            sequence=sequence,
                            heads=context["params"].H,
                            head_dim=context["params"].D,
                            dtype="bf16",
                        )
                    context["torch"].cuda.empty_cache()
                except Exception as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                    result["traceback"] = traceback.format_exc()
                candidate_results.append(result)

            best = select_fastest_correct_candidate(candidate_results)
            shape_results.append({
                "shape": shape_str(shape),
                "candidates": candidate_results,
                "best_correct_candidate": (
                    {
                        "candidate": best["candidate"],
                        "launch_overrides": best["launch_overrides"],
                        "custom_median_ms": best["timing"]["custom_median_ms"],
                        "speedup": best["timing"]["speedup"],
                        "custom_peak_extra_allocated_bytes": best["memory"]["custom"]["peak_extra_allocated_bytes"],
                    }
                    if best is not None else None
                ),
            })
        all_results[slot] = {"shapes": shape_results}
    return all_results


def build_optimization_report(environment, quick=False):
    report = {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PENDING",
        "environment": environment,
        "gpu_execution_status": "PENDING",
        "experiments": EXPERIMENT_HYPOTHESES,
        "results": {},
        "production_kernel_changes": [
            "GDN prefill releases consumed scratch references; arithmetic and launch configuration are unchanged."
        ],
        "timing_method": "Official gdnbench.kernel_bench.time_shape interleaved CUDA-event timing; only candidate correctness passes are timed.",
        "memory_method": "Tuning candidates use per-call extra allocated/reserved bytes; scratch-lifetime A/B uses scripts/benchmark_gdn_memory_lifetime.py.",
        "quick": quick,
        "blockers": environment.get("blockers", []),
        "note": "Static hypotheses and candidates are not measured improvements; no kernel defaults are changed.",
    }
    if environment.get("status") != "READY":
        return report

    try:
        from scripts.kernel_tuning import load_benchmark_context

        context = load_benchmark_context(ROOT)
        report["results"] = run_gdn_experiments(context, quick=quick)
        report["gpu_execution_status"] = "COMPLETED"
        report["status"] = "PASS" if all(
            all(shape["best_correct_candidate"] is not None for shape in kernel["shapes"])
            for kernel in report["results"].values()
        ) else "FAIL"
    except Exception as exc:
        report["gpu_execution_status"] = "ERROR"
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, help="JSON report path")
    parser.add_argument("--quick", action="store_true", help="Use evaluator quick timing intervals")
    args = parser.parse_args(argv)
    report = build_optimization_report(collect_environment(ROOT), quick=args.quick)
    path = write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"GDN memory optimization report saved to {path}")
    return 0 if report["status"] in ("PASS", "PENDING", "FAIL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
