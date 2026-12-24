#!/usr/bin/env python3
"""Run the official benchmark tools and archive their results in a common schema.

This command never launches Modal. GPU execution is delegated to the repository's
existing evaluator scripts after the shared NVIDIA L4 preflight has passed.
"""
import argparse
import copy
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.l4_pipeline import (  # noqa: E402
    collect_environment,
    readiness_blockers,
    write_json_report,
)


SCHEMA_VERSION = 1
STATUSES = {"PENDING", "BLOCKED", "SKIPPED", "PASSED", "FAILED"}
KERNELS = (
    "gdn_prefill",
    "gdn_decode",
    "gated_rmsnorm",
    "conv1d_prefill",
    "conv1d_decode",
)
KERNEL_CASE_DTYPE = {
    "conv1d_prefill": "activation/conv_weight=torch.bfloat16",
    "conv1d_decode": "activation/state/conv_weight=torch.bfloat16",
    "gdn_prefill": "activation/gates/A_log/dt_bias=torch.bfloat16; state_output=torch.float32",
    "gdn_decode": "activation/gates=torch.bfloat16; recurrent_state=torch.float32",
    "gated_rmsnorm": "x/z/weight=torch.bfloat16",
}
RUN_ROOT = os.path.join(ROOT, "my_submission", "reports", "benchmarks")


def timestamp_utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _git_value(*args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def collect_metadata(environment):
    """Record active runtime metadata separately from driver-visible hardware."""
    cuda_devices = environment.get("cuda", {}).get("devices", [])
    nvidia_devices = environment.get("nvidia_smi", {}).get("devices", [])
    active_gpu = environment.get("gpu") or (cuda_devices[0] if cuda_devices else None)
    driver_gpu = nvidia_devices[0] if nvidia_devices else None
    gpu = active_gpu or driver_gpu
    total_memory = None
    if active_gpu:
        total_memory = active_gpu.get("total_vram_bytes")
    if total_memory is None and driver_gpu and driver_gpu.get("total_vram_mib") is not None:
        total_memory = int(driver_gpu["total_vram_mib"]) * 1024 * 1024

    dependencies = environment.get("dependencies", {})
    git_status = _git_value("status", "--porcelain")
    return {
        "git": {
            "commit_sha": _git_value("rev-parse", "HEAD"),
            "branch": _git_value("branch", "--show-current"),
            "worktree_dirty": bool(git_status) if git_status is not None else None,
        },
        "environment": {
            "hardware_name": gpu.get("name") if gpu else None,
            "compute_capability": gpu.get("compute_capability") if gpu else None,
            "gpu_memory_bytes": total_memory,
            "cuda_version": environment.get("pytorch", {}).get("cuda_build"),
            "cuda_toolkit_version": environment.get("cuda_toolkit", {}).get("version"),
            "pytorch_version": environment.get("pytorch", {}).get("version"),
            "triton_version": dependencies.get("triton", {}).get("version"),
            "python_version": environment.get("python", {}).get(
                "version", platform.python_version()
            ),
            "target_gpu": environment.get("target_gpu", "NVIDIA L4 (24 GB)"),
            "target_gpu_match": bool(environment.get("target_gpu_match", False)),
        },
    }


def _dimensions():
    try:
        from gdnbench.config import load_dims, model_path

        dims = load_dims(model_path())
        return {
            "conv_channels": dims.conv_dim,
            "conv_kernel": dims.conv_k,
            "linear_heads": dims.lin_heads,
            "linear_key_dim": dims.lin_dk,
            "linear_value_dim": dims.lin_dv,
            "rmsnorm_width": dims.lin_dv,
            "rmsnorm_epsilon": dims.eps,
            "model_hidden_size": dims.hidden,
        }, None
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def _official_kernel_cases(quick):
    from gdnbench.settings import BENCH_SHAPES

    dimensions, dimensions_error = _dimensions()
    repetitions = {
        "mode": "quick" if quick else "full",
        "warmup_calls_per_candidate": 2,
        "estimate_calls_per_candidate": 3,
        "target_seconds": 0.4 if quick else 1.5,
        "minimum_repetitions": 5 if quick else 10,
        "maximum_repetitions": 600,
        "timing_method": "Interleaved CUDA events with L2 flush and GPU spin",
    }
    cases = []
    for kernel in KERNELS:
        for shape in BENCH_SHAPES[kernel]:
            shape_list = list(shape) if isinstance(shape, tuple) else [shape]
            shape_key = "x".join(map(str, shape)) if isinstance(shape, tuple) else str(shape)
            input_dims = {}
            batch = None
            sequence = None
            processed = None
            unit = None
            if kernel.endswith("_prefill"):
                batch, sequence = shape
                processed, unit = batch * sequence, "tokens"
                input_dims = {
                    "activations": [batch, sequence, dimensions.get("conv_channels")
                                    if kernel == "conv1d_prefill" else (
                                        3 * dimensions["linear_heads"] * dimensions["linear_key_dim"]
                                        if dimensions else None
                                    )],
                }
                if kernel == "gdn_prefill":
                    input_dims.update({
                        "beta": [batch, sequence, dimensions.get("linear_heads")],
                        "decay": [batch, sequence, dimensions.get("linear_heads")],
                        "A_log": [dimensions.get("linear_heads")],
                        "dt_bias": [dimensions.get("linear_heads")],
                        "state_output": [batch, dimensions.get("linear_heads"),
                                         dimensions.get("linear_value_dim"),
                                         dimensions.get("linear_value_dim")],
                    })
                else:
                    input_dims["conv_weight"] = [
                        dimensions.get("conv_channels"), dimensions.get("conv_kernel")
                    ]
            elif kernel == "conv1d_decode":
                batch = shape
                processed, unit = batch, "sequences"
                input_dims = {
                    "activation": [batch, dimensions.get("conv_channels")],
                    "conv_state": [batch, dimensions.get("conv_channels"),
                                   dimensions.get("conv_kernel")],
                    "conv_weight": [dimensions.get("conv_channels"),
                                    dimensions.get("conv_kernel")],
                }
            elif kernel == "gdn_decode":
                batch = shape
                processed, unit = batch, "sequences"
                input_dims = {
                    "activation": [batch, dimensions.get("conv_channels")],
                    "beta": [batch, dimensions.get("linear_heads")],
                    "decay": [batch, dimensions.get("linear_heads")],
                    "recurrent_state": [batch, dimensions.get("linear_heads"),
                                        dimensions.get("linear_value_dim"),
                                        dimensions.get("linear_value_dim")],
                }
            else:
                input_dims = {
                    "x": [shape, dimensions.get("rmsnorm_width")],
                    "z": [shape, dimensions.get("rmsnorm_width")],
                    "weight": [dimensions.get("rmsnorm_width")],
                    "epsilon": dimensions.get("rmsnorm_epsilon"),
                }
                processed, unit = shape, "rows"

            configuration = {
                "official_shape": shape_list,
                "shape_key": shape_key,
                "model_dimensions": dimensions,
                "timing": repetitions,
                "launch_configuration_source": f"my_submission/kernels/{kernel}.py",
            }
            if dimensions_error:
                configuration["dimension_metadata_error"] = dimensions_error
            cases.append({
                "case_id": f"{kernel}:{shape_key}",
                "kernel": kernel,
                "batch_size": batch,
                "sequence_length": sequence,
                "input_dimensions": input_dims,
                "dtype": KERNEL_CASE_DTYPE[kernel],
                "configuration": configuration,
                "processed_items": processed,
                "throughput_unit": unit,
            })
    return cases


def _official_e2e_cases(quick):
    from gdnbench.settings import E2E_ROUNDS, E2E_SCENARIOS, E2E_TOP1_MIN, E2E_KL_MAX

    cases = []
    for scenario in E2E_SCENARIOS:
        batch, prompt = scenario["batch"], scenario["prompt"]
        steps = scenario.get("steps")
        cases.append({
            "case_id": f"e2e:{scenario['name']}",
            "scenario": scenario["name"],
            "batch_size": batch,
            "sequence_length": prompt,
            "input_dimensions": {
                "prompt_token_ids": [batch, prompt],
                "decode_token_ids": [batch, steps] if steps is not None else None,
            },
            "dtype": "token_ids=torch.int64; model weights/activations=torch.bfloat16",
            "configuration": {
                "official_scenario": copy.deepcopy(scenario),
                "correctness_thresholds": {
                    "top1_agreement_minimum": E2E_TOP1_MIN,
                    "mean_kl_maximum": E2E_KL_MAX,
                },
                "timing_rounds": 3 if quick else E2E_ROUNDS,
                "paired_decode_rounds": max(2, (3 if quick else E2E_ROUNDS) // 3),
                "measurement_repetitions": (
                    scenario["steps"] * max(2, (3 if quick else E2E_ROUNDS) // 3)
                    if scenario["kind"] == "decode"
                    else (3 if quick else E2E_ROUNDS)
                ),
                "timing_rounds_source": "gdnbench.settings.E2E_ROUNDS",
                "quick_mode": quick,
            },
            "processed_items": batch * prompt if scenario["kind"] == "prefill" else batch,
            "throughput_unit": "tokens",
        })
    return cases


def _memory_cases(quick):
    cases = [case for case in _official_kernel_cases(quick) if case["kernel"] == "gdn_prefill"]
    for case in cases:
        case["case_id"] = case["case_id"].replace("gdn_prefill:", "gdn_prefill_memory_lifetime:")
        case["benchmark"] = "GDN prefill scratch-lifetime A/B"
    return cases


def _empty_side(status, correctness_status=None, error=None):
    return {
        "status": status,
        "correctness_status": correctness_status or status,
        "latency_ms": {"median": None, "min": None, "max": None, "mean": None, "p95": None},
        "repetitions": None,
        "memory_measurement_repetitions": None,
        "throughput": {"value": None, "unit": None},
        "memory_bytes": {
            "peak_allocated": None,
            "peak_reserved": None,
            "peak_extra_allocated": None,
            "peak_extra_reserved": None,
        },
        "error": error,
    }


def _make_result(result_type, run_id, metadata, cases, status, quick, blockers=None, error=None):
    built_cases = []
    for source in cases:
        case = copy.deepcopy(source)
        case["status"] = "PENDING" if status == "BLOCKED" else status
        case["baseline"] = _empty_side(
            "PENDING" if status == "BLOCKED" else status,
            "PENDING" if status == "BLOCKED" else status,
            error,
        )
        case["optimized"] = _empty_side(
            "PENDING" if status == "BLOCKED" else status,
            "PENDING" if status == "BLOCKED" else status,
            error,
        )
        case["comparison"] = {"speedup": None, "latency_reduction_percent": None}
        built_cases.append(case)
    return {
        "schema_version": SCHEMA_VERSION,
        "result_type": result_type,
        "run_id": run_id,
        "generated_at_utc": timestamp_utc(),
        "status": status,
        "data_origin": "not_measured",
        "git": metadata["git"],
        "environment": metadata["environment"],
        "configuration": {"quick_mode": quick},
        "cases": built_cases,
        "blockers": list(blockers or []),
        "error": error,
    }


def build_pending_results(run_id, metadata, quick, blockers, requested):
    specs = {
        "kernel": _official_kernel_cases(quick),
        "e2e": _official_e2e_cases(quick),
        "memory": _memory_cases(quick),
    }
    results = {}
    for name, cases in specs.items():
        status = "BLOCKED" if name in requested else "SKIPPED"
        results[name] = _make_result(
            name,
            run_id,
            metadata,
            cases,
            status,
            quick,
            blockers=blockers if status == "BLOCKED" else [],
            error=None if status == "BLOCKED" else "Category was not requested in this run.",
        )
    return results


def _latency_stats(median=None, minimum=None, maximum=None, mean=None, p95=None):
    return {"median": median, "min": minimum, "max": maximum, "mean": mean, "p95": p95}


def _mark_measurement(
    side,
    stats,
    repetitions,
    correctness_status,
    throughput=None,
    memory=None,
    error=None,
    measurement_status=None,
):
    if measurement_status is None:
        if correctness_status == "FAILED":
            measurement_status = "FAILED"
        elif correctness_status == "SKIPPED":
            measurement_status = "SKIPPED"
        else:
            measurement_status = "PASSED" if stats["median"] is not None else "FAILED"
    side.update({
        "status": measurement_status,
        "correctness_status": correctness_status,
        "latency_ms": stats,
        "repetitions": repetitions,
        "error": error,
    })
    if throughput:
        side["throughput"] = throughput
    if memory:
        side["memory_bytes"].update(memory)
        if any(value is not None for value in memory.values()):
            side["memory_measurement_repetitions"] = 1


def _map_kernel_results(result, raw):
    raw_kernels = raw.get("kernels", {})
    for case in result["cases"]:
        kernel = case["kernel"]
        raw_kernel = raw_kernels.get(kernel)
        if raw_kernel is None:
            for side in ("baseline", "optimized"):
                case[side] = _empty_side("FAILED", "FAILED", f"Official runner omitted kernel {kernel}.")
            case["status"] = "FAILED"
            continue
        shape = case["configuration"]["shape_key"]
        raw_shape = next((entry for entry in raw_kernel.get("shapes", []) if entry.get("shape") == shape), None)
        if raw_shape is None:
            message = f"Official runner omitted shape {shape}."
            for side in ("baseline", "optimized"):
                case[side] = _empty_side("FAILED", "FAILED", message)
            case["status"] = "FAILED"
            continue
        passed = bool(raw_kernel.get("passed") and raw_shape.get("correctness_passed"))
        correctness = "PASSED" if passed else "FAILED"
        timing = raw_shape.get("timing") or {}
        repetitions = timing.get("repetitions")
        memory = raw_shape.get("memory") or {}
        reference_memory = memory.get("reference") or {}
        optimized_memory = memory.get("custom") or {}
        reference_stats = _latency_stats(
            timing.get("reference_median_ms"), timing.get("reference_min_ms"),
            timing.get("reference_max_ms"), timing.get("reference_mean_ms"),
            timing.get("reference_p95_ms"),
        )
        optimized_stats = _latency_stats(
            timing.get("custom_median_ms"), timing.get("custom_min_ms"),
            timing.get("custom_max_ms"), timing.get("custom_mean_ms"),
            timing.get("custom_p95_ms"),
        )
        if not passed:
            reference_stats = _latency_stats()
            optimized_stats = _latency_stats()
            repetitions = None
            reference_memory = {}
            optimized_memory = {}
        message = raw_shape.get("error")
        if not passed and not message:
            message = "Official correctness checks failed; timing is gated."
        throughput = raw_shape.get("throughput") or {}
        _mark_measurement(
            case["baseline"], reference_stats, repetitions, "PASSED" if passed else "SKIPPED",
            throughput={
                "value": (case["processed_items"] / (reference_stats["median"] / 1000.0))
                if reference_stats["median"] and case["processed_items"] is not None else None,
                "unit": case["throughput_unit"],
            },
            memory={
                "peak_extra_allocated": reference_memory.get("peak_extra_allocated_bytes"),
                "peak_extra_reserved": reference_memory.get("peak_extra_reserved_bytes"),
            },
            error=message,
            measurement_status=None if passed else "SKIPPED",
        )
        _mark_measurement(
            case["optimized"], optimized_stats, repetitions, correctness,
            throughput={
                "value": (case["processed_items"] / (optimized_stats["median"] / 1000.0))
                if optimized_stats["median"] and case["processed_items"] is not None else None,
                "unit": case["throughput_unit"],
            },
            memory={
                "peak_extra_allocated": optimized_memory.get("peak_extra_allocated_bytes"),
                "peak_extra_reserved": optimized_memory.get("peak_extra_reserved_bytes"),
            },
            error=message,
        )
        case["status"] = "PASSED" if case["optimized"]["status"] == "PASSED" else "FAILED"
        if case["status"] == "PASSED":
            case["comparison"] = calculate_metrics(
                reference_stats["median"],
                optimized_stats["median"],
                case["processed_items"],
                f"{case['throughput_unit']}/second",
            )
            case["memory_delta"] = _memory_delta(
                case["baseline"]["memory_bytes"], case["optimized"]["memory_bytes"]
            )
    result["status"] = _category_status(result["cases"])
    result["data_origin"] = "measured" if any(
        case[side]["latency_ms"]["median"] is not None
        for case in result["cases"] for side in ("baseline", "optimized")
    ) else "not_measured"


def _map_e2e_results(result, raw):
    e2e = raw.get("e2e") or {}
    correctness = e2e.get("correctness") or {}
    correct = bool(correctness.get("passed"))
    timing_by_name = {entry.get("scenario"): entry for entry in e2e.get("timing", [])}
    for case in result["cases"]:
        timing = timing_by_name.get(case["scenario"])
        if not correct:
            message = correctness.get("error") or "Official E2E correctness thresholds failed; timing is gated."
            case["baseline"] = _empty_side("SKIPPED", "PASSED")
            case["optimized"] = _empty_side("FAILED", "FAILED", message)
            case["status"] = "FAILED"
        elif timing is None:
            message = e2e.get("error") or "Official evaluator omitted this E2E timing scenario."
            case["baseline"] = _empty_side("SKIPPED", "PASSED", message)
            case["optimized"] = _empty_side("FAILED", "PASSED", message)
            case["status"] = "FAILED"
        else:
            base_ms, optimized_ms = timing.get("baseline_ms"), timing.get("submission_ms")
            case["correctness_metrics"] = {
                "top1_agreement": correctness.get("top1"),
                "mean_kl_divergence": correctness.get("kl_mean"),
                "finite_logits": correctness.get("finite"),
                "positions": correctness.get("positions"),
            }
            for side, latency in (("baseline", base_ms), ("optimized", optimized_ms)):
                throughput = timing.get("throughput", {}).get(
                    "baseline" if side == "baseline" else "submission"
                )
                peak = timing.get("peak_memory", {}).get(
                    "baseline" if side == "baseline" else "submission", {}
                )
                _mark_measurement(
                    case[side],
                    _latency_stats(median=latency),
                    case["configuration"].get("measurement_repetitions"),
                    "PASSED",
                    throughput={"value": throughput, "unit": "tokens/second"},
                    memory={
                        "peak_allocated": peak.get("peak_allocated_bytes"),
                        "peak_reserved": peak.get("peak_reserved_bytes"),
                        "peak_extra_allocated": peak.get("peak_extra_allocated_bytes"),
                        "peak_extra_reserved": peak.get("peak_extra_reserved_bytes"),
                    },
                )
            case["status"] = (
                "PASSED"
                if case["baseline"]["status"] == "PASSED"
                and case["optimized"]["status"] == "PASSED"
                else "FAILED"
            )
            case["memory_delta"] = _memory_delta(
                case["baseline"]["memory_bytes"], case["optimized"]["memory_bytes"]
            )
            if case["status"] == "PASSED":
                case["comparison"] = calculate_metrics(
                    base_ms, optimized_ms, case["processed_items"], "tokens/second"
                )
    result["correctness"] = {
        "passed": correct,
        "top1_agreement": correctness.get("top1"),
        "mean_kl_divergence": correctness.get("kl_mean"),
        "finite_logits": correctness.get("finite"),
        "positions": correctness.get("positions"),
        "official_thresholds": result["cases"][0]["configuration"]["correctness_thresholds"]
        if result["cases"] else {},
    }
    result["status"] = _category_status(result["cases"])
    result["data_origin"] = "measured" if any(
        case["optimized"]["latency_ms"]["median"] is not None for case in result["cases"]
    ) else "not_measured"
    if not correct:
        result["status"] = "FAILED"
    elif e2e.get("error"):
        result["error"] = e2e["error"]


def _map_memory_results(result, raw):
    by_shape = {entry.get("shape"): entry for entry in raw.get("measurements", [])}
    overall_correct = bool((raw.get("correctness") or {}).get("passed"))
    for case in result["cases"]:
        shape = case["configuration"]["shape_key"]
        measured = by_shape.get(shape)
        if not overall_correct:
            error = "Memory measurements are correctness-gated; official checks failed."
            case["baseline"] = _empty_side("SKIPPED", "FAILED", error)
            case["optimized"] = _empty_side("SKIPPED", "FAILED", error)
            case["status"] = "SKIPPED"
            continue
        if not measured or measured.get("status") != "MEASURED":
            message = (measured or {}).get("reason") or (measured or {}).get("status") or (
                raw.get("error") or "Memory runner omitted this official shape."
            )
            case["baseline"] = _empty_side("SKIPPED", "PASSED", message)
            case["optimized"] = _empty_side("SKIPPED", "PASSED", message)
            case["status"] = "SKIPPED"
            continue
        latency = measured.get("latency") or {}
        for side, source, key in (
            ("baseline", measured["baseline"], "baseline_median_ms"),
            ("optimized", measured["optimized"], "optimized_median_ms"),
        ):
            median = latency.get(key)
            memory = {
                "peak_allocated": source.get("peak_allocated_bytes"),
                "peak_reserved": source.get("peak_reserved_bytes"),
                "peak_extra_allocated": source.get("peak_extra_allocated_bytes"),
                "peak_extra_reserved": source.get("peak_extra_reserved_bytes"),
            }
            _mark_measurement(
                case[side],
                _latency_stats(median=median),
                latency.get("repetitions"),
                "PASSED",
                throughput={
                    "value": case["processed_items"] / (median / 1000.0)
                    if median and case["processed_items"] else None,
                    "unit": case["throughput_unit"],
                },
                memory=memory,
            )
        case["memory_delta"] = measured.get("memory_delta")
        case["baseline_optimized_exact_equal"] = measured.get("baseline_optimized_exact_equal")
        case["status"] = (
            "PASSED"
            if case["baseline"]["status"] == "PASSED" and case["optimized"]["status"] == "PASSED"
            else "FAILED"
        )
        if case["status"] == "PASSED":
            case["comparison"] = calculate_metrics(
                latency.get("baseline_median_ms"),
                latency.get("optimized_median_ms"),
                case["processed_items"],
                f"{case['throughput_unit']}/second",
            )
    result["status"] = _category_status(result["cases"])
    result["data_origin"] = "measured" if any(
        case["optimized"]["memory_bytes"]["peak_allocated"] is not None
        for case in result["cases"]
    ) else "not_measured"


def _category_status(cases):
    statuses = [case["status"] for case in cases]
    if statuses and all(status == "PASSED" for status in statuses):
        return "PASSED"
    if statuses and all(status == "SKIPPED" for status in statuses):
        return "SKIPPED"
    if any(status == "FAILED" for status in statuses):
        return "FAILED"
    if any(status == "PASSED" for status in statuses):
        return "FAILED"
    return "PENDING"


def _memory_delta(baseline, optimized):
    delta = {}
    for name in ("peak_allocated", "peak_reserved", "peak_extra_allocated", "peak_extra_reserved"):
        before, after = baseline.get(name), optimized.get(name)
        delta[f"{name}_bytes_saved"] = before - after if before is not None and after is not None else None
        delta[f"{name}_reduction_percent"] = (
            (before - after) * 100.0 / before
            if before is not None and after is not None and before > 0 else None
        )
    return delta


def calculate_metrics(baseline_ms, optimized_ms, processed_items=None, throughput_unit="items/second"):
    if not _positive_finite(baseline_ms) or not _positive_finite(optimized_ms):
        return {
            "speedup": None,
            "latency_reduction_percent": None,
            "throughput": None,
            "throughput_unit": throughput_unit if processed_items is not None else None,
        }
    throughput = None
    if processed_items is not None:
        if not _positive_finite(processed_items):
            raise ValueError("processed_items must be a positive finite number")
        throughput = processed_items / (optimized_ms / 1000.0)
    return {
        "speedup": baseline_ms / optimized_ms,
        "latency_reduction_percent": ((baseline_ms - optimized_ms) / baseline_ms) * 100.0,
        "throughput": throughput,
        "throughput_unit": throughput_unit if throughput is not None else None,
    }


def _positive_finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _new_run_id():
    stamp = datetime.now(timezone.utc).strftime("%y%j")
    return stamp


def _base36(value):
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    output = ""
    while value:
        value, remainder = divmod(value, len(alphabet))
        output = alphabet[remainder] + output
    return output or "0"


def _create_run_directory(output_root, run_id=None):
    os.makedirs(output_root, exist_ok=True)
    base = run_id or _new_run_id()
    candidate = base
    suffix = 0
    while True:
        path = os.path.join(output_root, candidate)
        try:
            os.makedirs(path, exist_ok=False)
            return candidate, path
        except FileExistsError:
            suffix += 1
            candidate = f"{base}{_base36(suffix)}"


def _write_result(path, result):
    errors = validate_result(result)
    if errors:
        raise ValueError("Refusing to write invalid benchmark result: " + "; ".join(errors))
    return write_json_report(path, result)


def _read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _run_existing_tool(command, raw_path, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        with open(log_path, "w", encoding="utf-8") as stream:
            stream.write("COMMAND: " + subprocess.list2cmdline(command) + "\n")
            stream.write(f"RUNNER START FAILED: {type(exc).__name__}: {exc}\n")
        return None, f"Could not start runner: {type(exc).__name__}: {exc}"
    with open(log_path, "w", encoding="utf-8") as stream:
        stream.write("COMMAND: " + subprocess.list2cmdline(command) + "\n")
        stream.write(f"EXIT CODE: {completed.returncode}\n\nSTDOUT:\n")
        stream.write(completed.stdout or "")
        stream.write("\nSTDERR:\n")
        stream.write(completed.stderr or "")
    if not os.path.isfile(raw_path):
        return None, f"Runner exited {completed.returncode} without writing {os.path.basename(raw_path)}."
    try:
        raw = _read_json(raw_path)
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read runner JSON: {type(exc).__name__}: {exc}"
    return raw, (f"Runner exited with code {completed.returncode}." if completed.returncode else None)


def _failed_category(result, message):
    result["status"] = "FAILED"
    result["data_origin"] = "not_measured"
    result["error"] = message
    for case in result["cases"]:
        case["status"] = "FAILED"
        case["baseline"] = _empty_side("SKIPPED", "PENDING", message)
        case["optimized"] = _empty_side("FAILED", "PENDING", message)


def _tool_command(category, submission, raw_path, quick):
    if category == "kernel":
        command = [
            sys.executable,
            os.path.join("scripts", "benchmark_l4_kernels.py"),
            "--submission", submission,
            "--out", raw_path,
        ]
    elif category == "e2e":
        command = [
            sys.executable,
            "evaluate.py",
            submission,
            "--e2e-only",
            "--out", raw_path,
        ]
    else:
        command = [
            sys.executable,
            os.path.join("scripts", "benchmark_gdn_memory_lifetime.py"),
            "--out", raw_path,
        ]
    if quick:
        command.append("--quick")
    return command


def _make_summary(run_id, metadata, results, blockers):
    categories = {}
    for name, result in results.items():
        case_statuses = [case["status"] for case in result.get("cases", [])]
        categories[name] = {
            "status": result["status"],
            "total_cases": len(case_statuses),
            "blocked": 1 if result["status"] == "BLOCKED" else 0,
            "passed": case_statuses.count("PASSED"),
            "failed": case_statuses.count("FAILED"),
            "pending": case_statuses.count("PENDING"),
            "skipped": case_statuses.count("SKIPPED"),
            "result_file": f"{name}_benchmark_results.json",
        }
    statuses = [entry["status"] for entry in categories.values()]
    status = "FAILED" if "FAILED" in statuses else (
        "BLOCKED" if "BLOCKED" in statuses else (
            "PENDING" if "PENDING" in statuses else (
                "PASSED" if "PASSED" in statuses else "SKIPPED"
            )
        )
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "result_type": "summary",
        "run_id": run_id,
        "generated_at_utc": timestamp_utc(),
        "status": status,
        "data_origin": "measured" if any(
            result.get("data_origin") == "measured" for result in results.values()
        ) else "not_measured",
        "git": metadata["git"],
        "environment": metadata["environment"],
        "categories": categories,
        "blockers": list(blockers),
        "limitations": [
            "Only the official four E2E scenarios in gdnbench.settings.E2E_SCENARIOS are benchmarked.",
            "The standalone memory-lifetime suite covers GDN prefill; kernel and E2E results also include their runner-provided peak-memory measurements.",
            "A blocked or skipped case has null measurements; it is never represented by zero.",
        ],
    }


def _run(args):
    run_id, run_dir = _create_run_directory(args.output_root, args.run_id)
    environment = collect_environment(ROOT)
    metadata = collect_metadata(environment)
    blockers = readiness_blockers(environment)
    requested = {"kernel", "e2e", "memory"} if args.suite == "all" else {args.suite}
    results = build_pending_results(run_id, metadata, args.quick, blockers, requested)
    for result in results.values():
        result["configuration"].update({
            "submission": os.path.abspath(args.submission),
            "quick_mode": args.quick,
        })

    if not blockers:
        raw_dir = os.path.join(run_dir, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        for category in ("kernel", "e2e", "memory"):
            if category not in requested:
                continue
            raw_name = {
                "kernel": "kernel_runner.json",
                "e2e": "e2e_evaluator.json",
                "memory": "memory_runner.json",
            }[category]
            raw_path = os.path.join(raw_dir, raw_name)
            log_path = os.path.join(raw_dir, raw_name.replace(".json", ".log"))
            raw, runner_error = _run_existing_tool(
                _tool_command(category, args.submission, raw_path, args.quick),
                raw_path,
                log_path,
            )
            if raw is None:
                _failed_category(results[category], runner_error or "Runner produced no result.")
            elif raw.get("status") == "PENDING":
                results[category]["status"] = "BLOCKED"
                results[category]["blockers"] = raw.get("blockers", [])
                results[category]["error"] = runner_error or raw.get("reason")
            else:
                if category == "kernel":
                    _map_kernel_results(results[category], raw)
                elif category == "e2e":
                    _map_e2e_results(results[category], raw)
                else:
                    _map_memory_results(results[category], raw)
                if runner_error:
                    results[category]["error"] = runner_error
                    results[category]["status"] = "FAILED"
                elif raw.get("status") in {
                    "ERROR", "FAIL", "FAILED", "PARTIAL", "SKIPPED_CORRECTNESS_FAILURE"
                }:
                    results[category]["error"] = raw.get("error") or (
                        f"Official runner status: {raw['status']}"
                    )
                    results[category]["status"] = "FAILED"

    for category, result in results.items():
        output_path = os.path.join(run_dir, f"{category}_benchmark_results.json")
        _write_result(output_path, result)
    summary = _make_summary(run_id, metadata, results, blockers)
    summary_path = os.path.join(run_dir, "benchmark_summary.json")
    write_json_report(summary_path, summary)
    markdown_path = os.path.join(run_dir, "benchmark_report.md")
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(render_markdown(summary, results))
    print(f"Benchmark run: {run_id}")
    print(f"Summary: {summary_path}")
    print(f"Report: {markdown_path}")
    print(f"Status: {summary['status']}")
    return 0 if summary["status"] in ("PASSED", "BLOCKED", "PENDING", "SKIPPED") else 1


def validate_result(result):
    errors = []
    if not isinstance(result, dict):
        return ["top-level JSON value must be an object"]
    if result.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must equal {SCHEMA_VERSION}")
    if result.get("status") not in STATUSES:
        errors.append(f"status must be one of {sorted(STATUSES)}")
    if not isinstance(result.get("run_id"), str) or not result.get("run_id"):
        errors.append("run_id must be a non-empty string")
    if not isinstance(result.get("generated_at_utc"), str):
        errors.append("generated_at_utc must be a string")
    if result.get("data_origin") not in {"measured", "not_measured", "synthetic_test_fixture"}:
        errors.append("data_origin must identify measured, not_measured, or test-fixture data")
    environment = result.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
        environment = {}
    for key in (
        "hardware_name",
        "compute_capability",
        "gpu_memory_bytes",
        "cuda_version",
        "pytorch_version",
        "triton_version",
        "python_version",
    ):
        if key not in environment:
            errors.append(f"environment.{key} is required (use null when unavailable)")
    result_type = result.get("result_type")
    if result_type == "summary":
        if not isinstance(result.get("categories"), dict):
            errors.append("summary categories must be an object")
        return errors
    if result_type not in {"kernel", "e2e", "memory", "comparison"}:
        errors.append("result_type must be kernel, e2e, memory, comparison, or summary")
    if not isinstance(result.get("cases"), list):
        errors.append("cases must be an array")
        return errors
    seen = set()
    for index, case in enumerate(result["cases"]):
        prefix = f"cases[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{prefix} must be an object")
            continue
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            errors.append(f"{prefix}.case_id must be a non-empty string")
        elif case_id in seen:
            errors.append(f"duplicate case_id: {case_id}")
        else:
            seen.add(case_id)
        if case.get("status") not in STATUSES:
            errors.append(f"{prefix}.status must be one of {sorted(STATUSES)}")
        if not isinstance(case.get("configuration"), dict):
            errors.append(f"{prefix}.configuration must be an object")
        processed_items = case.get("processed_items")
        if processed_items is not None and not _positive_finite(processed_items):
            errors.append(f"{prefix}.processed_items must be null or positive and finite")
        for side_name in ("baseline", "optimized"):
            side = case.get(side_name)
            if not isinstance(side, dict):
                errors.append(f"{prefix}.{side_name} must be an object")
                continue
            if side.get("status") not in STATUSES:
                errors.append(f"{prefix}.{side_name}.status is invalid")
            if side.get("correctness_status") not in STATUSES:
                errors.append(f"{prefix}.{side_name}.correctness_status is invalid")
            repetitions = side.get("repetitions")
            if repetitions is not None and (
                not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions <= 0
            ):
                errors.append(f"{prefix}.{side_name}.repetitions must be null or a positive integer")
            memory_repetitions = side.get("memory_measurement_repetitions")
            if memory_repetitions is not None and (
                not isinstance(memory_repetitions, int)
                or isinstance(memory_repetitions, bool)
                or memory_repetitions <= 0
            ):
                errors.append(f"{prefix}.{side_name}.memory_measurement_repetitions must be null or a positive integer")
            memory = side.get("memory_bytes")
            if not isinstance(memory, dict):
                errors.append(f"{prefix}.{side_name}.memory_bytes must be an object")
            else:
                for metric, value in memory.items():
                    if value is not None and (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                        or value < 0
                    ):
                        errors.append(f"{prefix}.{side_name}.memory_bytes.{metric} must be null or finite and non-negative")
            latency = side.get("latency_ms")
            if not isinstance(latency, dict):
                errors.append(f"{prefix}.{side_name}.latency_ms must be an object")
                continue
            for metric in ("median", "min", "max", "mean", "p95"):
                value = latency.get(metric)
                if value is not None and (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    errors.append(f"{prefix}.{side_name}.latency_ms.{metric} must be null or finite and non-negative")
            if side["status"] == "PASSED" and (
                side["correctness_status"] != "PASSED"
                or not _positive_finite(latency.get("median"))
            ):
                errors.append(f"{prefix}.{side_name} passed without correctness and a positive latency")
            if side["status"] != "PASSED" and any(latency.get(metric) is not None for metric in latency):
                errors.append(f"{prefix}.{side_name} has timing despite status {side['status']}")
    return errors


def _environment_compatibility_errors(left, right):
    fields = (
        "hardware_name",
        "compute_capability",
        "gpu_memory_bytes",
        "cuda_version",
        "pytorch_version",
        "triton_version",
        "python_version",
    )
    mismatches = [
        f"{name}: {left.get(name)!r} != {right.get(name)!r}"
        for name in fields if left.get(name) != right.get(name)
    ]
    if not left.get("hardware_name") or not right.get("hardware_name"):
        mismatches.append("hardware_name is required for cross-run comparisons")
    return mismatches


def compare_results(baseline_result, optimized_result, baseline_side="baseline", optimized_side="optimized"):
    """Compare matching, correctness-passing cases only; incompatible conditions remain unmeasured."""
    for name, result in (("baseline", baseline_result), ("optimized", optimized_result)):
        errors = validate_result(result)
        if errors:
            raise ValueError(f"Invalid {name} result: " + "; ".join(errors))
    if baseline_result.get("result_type") != optimized_result.get("result_type"):
        raise ValueError("Baseline and optimized result types must match.")
    environment_errors = _environment_compatibility_errors(
        baseline_result["environment"], optimized_result["environment"]
    )
    optimized_cases = {case["case_id"]: case for case in optimized_result["cases"]}
    output_cases = []
    for base_case in baseline_result["cases"]:
        other = optimized_cases.get(base_case["case_id"])
        case = {
            "case_id": base_case["case_id"],
            "status": "PENDING",
            "configuration": base_case.get("configuration"),
            "processed_items": base_case.get("processed_items"),
            "throughput_unit": base_case.get("throughput_unit"),
            "baseline": copy.deepcopy(base_case.get(baseline_side, _empty_side("PENDING"))),
            "optimized": copy.deepcopy(
                other.get(optimized_side, _empty_side("PENDING")) if other else _empty_side("PENDING")
            ),
            "comparison": {
                "speedup": None,
                "latency_reduction_percent": None,
                "throughput": None,
                "throughput_unit": None,
            },
            "error": None,
        }
        if environment_errors:
            case["error"] = "Incompatible measurement environments: " + "; ".join(environment_errors)
        elif other is None:
            case["error"] = "No matching case in optimized result."
        elif base_case.get("configuration") != other.get("configuration"):
            case["error"] = "Input or benchmark configurations do not match."
        elif (
            case["baseline"].get("status") != "PASSED"
            or case["baseline"].get("correctness_status") != "PASSED"
            or case["optimized"].get("status") != "PASSED"
            or case["optimized"].get("correctness_status") != "PASSED"
        ):
            case["error"] = "Both runs must pass correctness before metrics are compared."
            case["status"] = "SKIPPED"
        else:
            base_ms = case["baseline"]["latency_ms"]["median"]
            optimized_ms = case["optimized"]["latency_ms"]["median"]
            metrics = calculate_metrics(
                base_ms,
                optimized_ms,
                base_case.get("processed_items"),
                f"{base_case.get('throughput_unit') or 'items'}/second",
            )
            case["comparison"] = metrics
            case["status"] = "PASSED" if metrics["speedup"] is not None else "SKIPPED"
        output_cases.append(case)

    metadata = {
        "git": optimized_result.get("git", {}),
        "environment": optimized_result["environment"],
    }
    result = _make_result(
        "comparison",
        optimized_result.get("run_id", "comparison"),
        metadata,
        [],
        "PENDING",
        False,
    )
    result["cases"] = output_cases
    result["configuration"] = {
        "baseline_run_id": baseline_result.get("run_id"),
        "optimized_run_id": optimized_result.get("run_id"),
        "baseline_side": baseline_side,
        "optimized_side": optimized_side,
    }
    result["status"] = _category_status(output_cases)
    if environment_errors:
        result["status"] = "FAILED"
    result["data_origin"] = "measured" if any(
        case["status"] == "PASSED" for case in output_cases
    ) else "not_measured"
    result["comparison_errors"] = environment_errors
    validation_errors = validate_result(result)
    if validation_errors:
        raise ValueError("Generated invalid comparison: " + "; ".join(validation_errors))
    return result


def render_markdown(summary, results=None):
    results = results or {}
    lines = [
        f"# Benchmark run {summary.get('run_id', 'unknown')}",
        "",
        f"- **Status:** `{summary.get('status', 'PENDING')}`",
        f"- **Generated (UTC):** {summary.get('generated_at_utc')}",
        f"- **Hardware:** {summary.get('environment', {}).get('hardware_name') or 'unavailable'}",
        f"- **Git:** `{summary.get('git', {}).get('commit_sha') or 'unknown'}` "
        f"({summary.get('git', {}).get('branch') or 'unknown branch'})",
        f"- **Data origin:** `{summary.get('data_origin', 'not_measured')}`",
        "",
        "| Suite | Status | Passed | Failed | Pending | Skipped |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, category in summary.get("categories", {}).items():
        lines.append(
            f"| {name} | {category.get('status')} | {category.get('passed', 0)} | "
            f"{category.get('failed', 0)} | {category.get('pending', 0)} | {category.get('skipped', 0)} |"
        )
    if summary.get("blockers"):
        lines.extend(["", "## Blockers", ""])
        lines.extend(f"- {blocker}" for blocker in summary["blockers"])
    if results:
        lines.extend(["", "## Case outcomes", ""])
        for category, result in results.items():
            lines.append(f"### {category}")
            lines.append("")
            for case in result.get("cases", []):
                baseline = case.get("baseline", {}).get("latency_ms", {}).get("median")
                optimized = case.get("optimized", {}).get("latency_ms", {}).get("median")
                speedup = case.get("comparison", {}).get("speedup")
                lines.append(
                    f"- `{case.get('case_id')}` - **{case.get('status')}** "
                    f"(baseline status={case.get('baseline', {}).get('status')}, "
                    f"optimized status={case.get('optimized', {}).get('status')}); "
                    f"baseline={_format_number(baseline)} ms, optimized={_format_number(optimized)} ms, "
                    f"speedup={_format_number(speedup)}"
                )
            lines.append("")
    lines.extend([
        "## Evidence notes",
        "",
        "Missing measurements are `null`; they are not zero. Static memory estimates are not VRAM measurements. "
        "Cross-run comparisons require matching hardware/software metadata, identical case configuration, and "
        "correctness-passing measurements.",
    ])
    return "\n".join(lines) + "\n"


def _format_number(value):
    return "pending" if value is None else f"{value:.4g}"


def _load_result_file(path):
    result = _read_json(path)
    errors = validate_result(result)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return result


def _validate_path(path):
    paths = [os.path.join(path, name) for name in sorted(os.listdir(path)) if name.endswith(".json")] \
        if os.path.isdir(path) else [path]
    if not paths:
        print("No JSON result files found.", file=sys.stderr)
        return 1
    failed = False
    for file_path in paths:
        try:
            result = _read_json(file_path)
            errors = validate_result(result)
        except (OSError, json.JSONDecodeError) as exc:
            errors = [f"{type(exc).__name__}: {exc}"]
        if errors:
            failed = True
            print(f"INVALID {file_path}: {'; '.join(errors)}")
        else:
            print(f"VALID {file_path}: {result.get('result_type')} / {result.get('status')}")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run an official suite or write an explicit blocked report")
    run_parser.add_argument("--suite", choices=("kernel", "e2e", "memory", "all"), default="all")
    run_parser.add_argument("--submission", default=os.path.join(ROOT, "my_submission"))
    run_parser.add_argument("--quick", action="store_true", help="use the official runners' shorter development timing")
    run_parser.add_argument("--output-root", default=RUN_ROOT)
    run_parser.add_argument("--run-id", help="optional archive directory name; collisions receive a numeric suffix")
    run_parser.set_defaults(func=_run)

    compare_parser = commands.add_parser("compare", help="compare two compatible normalized results")
    compare_parser.add_argument("--baseline", required=True)
    compare_parser.add_argument("--optimized", required=True)
    compare_parser.add_argument("--baseline-side", choices=("baseline", "optimized"), default="baseline")
    compare_parser.add_argument("--optimized-side", choices=("baseline", "optimized"), default="optimized")
    compare_parser.add_argument("--out", required=True)

    report_parser = commands.add_parser("report", help="generate Markdown from a run summary and category JSON")
    report_parser.add_argument("--run-dir", required=True)
    report_parser.add_argument("--out")

    validate_parser = commands.add_parser("validate", help="validate one result JSON or all top-level JSON files in a folder")
    validate_parser.add_argument("path")
    validate_parser.set_defaults(func=lambda args: _validate_path(args.path))

    args = parser.parse_args(argv)
    if args.command == "compare":
        comparison = compare_results(
            _load_result_file(args.baseline),
            _load_result_file(args.optimized),
            args.baseline_side,
            args.optimized_side,
        )
        _write_result(args.out, comparison)
        print(f"Comparison status: {comparison['status']}; report: {os.path.abspath(args.out)}")
        return 0 if comparison["status"] in ("PASSED", "PENDING", "SKIPPED") else 1
    if args.command == "report":
        summary_path = os.path.join(args.run_dir, "benchmark_summary.json")
        summary = _read_json(summary_path)
        results = {}
        for name in ("kernel", "e2e", "memory"):
            path = os.path.join(args.run_dir, f"{name}_benchmark_results.json")
            if os.path.isfile(path):
                results[name] = _load_result_file(path)
        report_path = args.out or os.path.join(args.run_dir, "benchmark_report.md")
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as stream:
            stream.write(render_markdown(summary, results))
        print(f"Markdown report: {os.path.abspath(report_path)}")
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
