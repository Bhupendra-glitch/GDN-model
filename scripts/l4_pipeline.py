"""Shared report and evaluator adapters for the L4 validation commands."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import traceback
from datetime import datetime, timezone


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(ROOT, "my_submission", "reports")
REQUIRED_DEPENDENCIES = {
    "torch": "torch",
    "triton": "triton",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
}


def timestamp_utc():
    return datetime.now(timezone.utc).isoformat()


def raise_for_command_failure(mode, returncode):
    if returncode != 0:
        raise RuntimeError(f"Modal {mode} command failed with exit code {returncode}")


def write_json_report(path, report):
    """Write JSON atomically, creating the parent directory when necessary."""
    path = os.path.abspath(path)
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".l4-report-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, default=str)
            stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return path


def _package_version(import_name, distribution_name):
    from importlib import metadata
    import importlib.util

    try:
        available = importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        return {"available": False, "version": None}
    try:
        version = metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        version = "installed (version unavailable)"
    return {"available": True, "version": version}


def _nvidia_smi_info():
    """Report driver-visible GPUs independently from the active PyTorch CUDA runtime."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "devices": [], "error": "nvidia-smi was not found."}
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        devices = []
        for line in result.stdout.splitlines():
            index, name, compute_capability, memory_total, driver_version = (
                field.strip() for field in line.split(",", 4)
            )
            devices.append(
                {
                    "index": int(index),
                    "name": name,
                    "compute_capability": compute_capability,
                    "total_vram_mib": int(memory_total),
                    "driver_version": driver_version,
                }
            )
        return {"available": True, "devices": devices, "error": None}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {
            "available": False,
            "devices": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def _cuda_toolkit_info():
    """Report the installed CUDA compiler toolkit separately from driver support."""
    executable = shutil.which("nvcc")
    if not executable:
        return {"available": False, "version": None, "error": "nvcc was not found."}
    try:
        result = subprocess.run(
            [executable, "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        match = re.search(r"\brelease\s+([^,\s]+)", result.stdout)
        if not match:
            return {
                "available": True,
                "version": None,
                "error": "Could not parse the CUDA toolkit version from nvcc output.",
            }
        return {"available": True, "version": match.group(1), "error": None}
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _resolve_model_path(repo_root):
    configured = os.environ.get("GDN_MODEL_PATH")
    if configured:
        return os.path.abspath(configured), None
    try:
        from huggingface_hub import snapshot_download

        model_path = snapshot_download("Qwen/Qwen3.5-0.8B", local_files_only=True)
        return os.path.abspath(model_path), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def inspect_model_directory(model_path):
    """Check that config and every indexed safetensors shard exist in a checkpoint directory."""
    if not model_path:
        return {
            "available": False,
            "path": None,
            "config_present": False,
            "safetensors_shards": [],
            "missing_shards": [],
            "error": "No model checkpoint directory was provided.",
        }
    model_path = os.path.abspath(model_path)
    config_path = os.path.join(model_path, "config.json")
    shard_paths = []
    missing_shards = []
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    try:
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as stream:
                weight_map = json.load(stream).get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            shard_paths = [os.path.join(model_path, name) for name in shard_names]
            missing_shards = [name for name, path in zip(shard_names, shard_paths) if not os.path.isfile(path)]
        else:
            shard_paths = [
                os.path.join(model_path, name)
                for name in sorted(os.listdir(model_path))
                if name.endswith(".safetensors")
            ]
        config_present = os.path.isfile(config_path)
        available = config_present and bool(shard_paths) and not missing_shards
        return {
            "available": available,
            "path": model_path,
            "config_present": config_present,
            "safetensors_shards": [os.path.basename(path) for path in shard_paths],
            "missing_shards": missing_shards,
            "error": None if available else "Expected config.json and all referenced safetensors shards.",
        }
    except (OSError, ValueError, TypeError) as exc:
        return {
            "available": False,
            "path": model_path,
            "config_present": False,
            "safetensors_shards": [],
            "missing_shards": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


def inspect_model_weights(repo_root=ROOT):
    model_path, resolution_error = _resolve_model_path(repo_root)
    if not model_path:
        return {
            "available": False,
            "path": None,
            "config_present": False,
            "safetensors_shards": [],
            "missing_shards": [],
            "error": resolution_error,
        }
    return inspect_model_directory(model_path)


def _cuda_triton_smoke_test(cuda_available, triton_available):
    if not cuda_available:
        return {
            "status": "SKIPPED",
            "passed": None,
            "error": "CUDA is unavailable.",
        }
    if not triton_available:
        return {
            "status": "BLOCKED",
            "passed": None,
            "error": "Triton is not installed.",
        }

    try:
        import torch
        import triton
        import triton.language as tl

        @triton.jit
        def add_one_kernel(X_ptr, Y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            values = tl.load(X_ptr + offsets, mask=offsets < N, other=0.0)
            tl.store(Y_ptr + offsets, values + 1.0, mask=offsets < N)

        @triton.jit
        def u64_bf16_bitcast_kernel(W_ptr, Out_ptr, C: tl.constexpr, BLOCK: tl.constexpr):
            c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = c < C
            w_u64 = tl.load(W_ptr + c, mask=mask, other=0).to(tl.uint64)
            w0 = (w_u64.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            tl.store(Out_ptr + c, w0.to(Out_ptr.dtype.element_ty), mask=mask)

        size = 257
        x = torch.arange(size, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        add_one_kernel[(triton.cdiv(size, 128),)](x, y, size, BLOCK=128)

        # Verify bf16 + uint64 view + bitcast=True used by conv1d_prefill/conv1d_decode
        w_bf16 = torch.randn(32, 4, device="cuda", dtype=torch.bfloat16)
        w_out = torch.empty(32, device="cuda", dtype=torch.bfloat16)
        u64_bf16_bitcast_kernel[(1,)](w_bf16.view(torch.uint64).view(32), w_out, 32, BLOCK=32)

        torch.cuda.synchronize()
        add_passed = bool(torch.equal(y, x + 1.0))
        bitcast_passed = bool(torch.equal(w_out, w_bf16[:, 0]))
        passed = add_passed and bitcast_passed
        return {
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "elements": size,
            "output_shape": list(y.shape),
            "output_dtype": str(y.dtype),
            "checks": {
                "fp32_add_one": add_passed,
                "bf16_uint64_bitcast": bitcast_passed,
            },
            "error": None if passed else "Triton CUDA smoke test output did not match expected values.",
        }
    except Exception as exc:
        return {
            "status": "FAIL",
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def collect_environment(repo_root=ROOT):
    """Collect software, CUDA/GPU, VRAM, dependency, and local model readiness."""
    dependencies = {
        name: _package_version(import_name, name)
        for name, import_name in REQUIRED_DEPENDENCIES.items()
    }

    torch_version = None
    cuda_build = None
    cuda = {"available": False, "device_count": 0, "devices": [], "error": None}
    try:
        import torch

        torch_version = torch.__version__
        cuda_build = torch.version.cuda
        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            cuda["device_count"] = torch.cuda.device_count()
            for index in range(cuda["device_count"]):
                props = torch.cuda.get_device_properties(index)
                try:
                    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                except TypeError:
                    with torch.cuda.device(index):
                        free_bytes, total_bytes = torch.cuda.mem_get_info()
                cuda["devices"].append(
                    {
                        "index": index,
                        "name": props.name,
                        "compute_capability": f"{props.major}.{props.minor}",
                        "total_vram_bytes": int(total_bytes),
                        "available_vram_bytes": int(free_bytes),
                    }
                )
    except Exception as exc:
        cuda["error"] = f"{type(exc).__name__}: {exc}"
        dependencies["torch"]["available"] = False

    model = inspect_model_weights(repo_root)
    nvidia_smi = _nvidia_smi_info()
    cuda_toolkit = _cuda_toolkit_info()
    cuda_triton_smoke_test = _cuda_triton_smoke_test(
        cuda["available"], dependencies["triton"]["available"]
    )
    blockers = []
    if not dependencies["torch"]["available"]:
        blockers.append("PyTorch is not installed or could not be imported.")
    if not cuda["available"]:
        blockers.append("CUDA is unavailable; an NVIDIA CUDA-enabled PyTorch runtime is required.")
    elif not any("L4" in device["name"] for device in cuda["devices"]):
        blockers.append("NVIDIA L4 was not detected; refusing to report non-L4 results as L4 benchmarks.")
    if not dependencies["triton"]["available"]:
        blockers.append("Triton is not installed; custom kernel imports and execution require Triton.")
    if cuda_triton_smoke_test["status"] == "FAIL":
        blockers.append(
            "CUDA/Triton compilation smoke test failed: "
            f"{cuda_triton_smoke_test['error']}"
        )
    for package in ("safetensors", "huggingface_hub"):
        if not dependencies[package]["available"]:
            blockers.append(f"Required dependency {package} is not installed.")
    if not model["available"]:
        blockers.append("Required Qwen3.5-0.8B model configuration/weights are unavailable.")

    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "READY" if not blockers else "BLOCKED",
        "python": {
            "version": ".".join(map(str, __import__("sys").version_info[:3])),
            "implementation": __import__("platform").python_implementation(),
            "platform": __import__("platform").platform(),
        },
        "pytorch": {"version": torch_version, "cuda_build": cuda_build},
        "triton": dependencies["triton"],
        "cuda": cuda,
        "cuda_triton_smoke_test": cuda_triton_smoke_test,
        "cuda_toolkit": cuda_toolkit,
        "gpu": cuda["devices"][0] if cuda["devices"] else None,
        "nvidia_smi": nvidia_smi,
        "dependencies": dependencies,
        "model_weights": model,
        "blockers": blockers,
        "target_gpu": "NVIDIA L4 (24 GB)",
        "target_gpu_match": bool(cuda["devices"] and "L4" in cuda["devices"][0]["name"]),
    }


def readiness_blockers(environment):
    blockers = list(environment.get("blockers", []))
    if not environment.get("cuda", {}).get("available", False):
        message = "CUDA is unavailable; an NVIDIA CUDA-enabled PyTorch runtime is required."
        if message not in blockers:
            blockers.append(message)
    elif not environment.get(
        "target_gpu_match",
        "L4" in (environment.get("gpu") or {}).get("name", ""),
    ):
        message = "NVIDIA L4 was not detected; refusing to report non-L4 results as L4 benchmarks."
        if message not in blockers:
            blockers.append(message)
    triton = environment.get("dependencies", {}).get("triton", {})
    if not triton.get("available", environment.get("triton", {}).get("available", False)):
        message = "Triton is not installed; custom kernel imports and execution require Triton."
        if message not in blockers:
            blockers.append(message)
    return blockers


def build_validation_report(results, environment=None, status=None, error=None):
    kernels = results or {}
    cases = [case for result in kernels.values() for case in result.get("cases", [])]
    passed = sum(bool(case.get("passed")) for case in cases)
    failed = len(cases) - passed
    if status is None:
        status = "PASS" if cases and failed == 0 else "FAIL"
    report = {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": status,
        "environment_status": environment.get("status") if environment else None,
        "gpu": environment.get("gpu") if environment else None,
        "summary": {
            "kernels": len(kernels),
            "cases": len(cases),
            "passed": passed,
            "failed": failed,
        },
        "kernels": kernels,
    }
    if environment and environment.get("blockers"):
        report["blockers"] = environment["blockers"]
    if error:
        report["error"] = error
    return report


def build_pending_benchmark_report(environment, reason=None):
    blockers = readiness_blockers(environment)
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PENDING",
        "environment_status": environment.get("status"),
        "gpu": environment.get("gpu"),
        "method": "gdnbench.kernel_bench.time_shape with official interleaved CUDA-event timing",
        "summary": {"kernels": 0, "shapes": 0},
        "kernels": {},
        "blockers": blockers,
        "reason": reason or "No authorized L4 GPU benchmark run has completed.",
    }


def _evaluate_official_case(slot, fn, args):
    """Apply the evaluator's reference, output, tolerance, finite, and input-mutation checks."""
    import torch

    from gdnbench.kernel_bench import SPEC, clone_args, compare, reference_outputs, run_slot

    refs = reference_outputs(slot, args)
    call_args = clone_args(args)
    originals = {
        index: value.clone()
        for index, value in enumerate(call_args)
        if isinstance(value, torch.Tensor) and index not in SPEC[slot]["inplace"]
    }
    outputs = run_slot(fn, slot, call_args)
    torch.cuda.synchronize()
    ok, metrics = compare(slot, outputs, refs)
    for metric, output, reference in zip(metrics, outputs, refs):
        metric["actual_shape"] = list(output.shape) if isinstance(output, torch.Tensor) else None
        metric["expected_shape"] = list(reference.shape)
        metric["actual_dtype"] = str(output.dtype) if isinstance(output, torch.Tensor) else None
        metric["expected_dtype"] = str(reference.dtype)
        metric["finite"] = bool(torch.isfinite(output.float()).all()) if isinstance(output, torch.Tensor) else False

    for index, original in originals.items():
        if not torch.equal(call_args[index], original):
            ok = False
            metrics.append({"error": f"input argument {index} was modified (only the in-place state may be written)"})

    inplace_state = []
    for state_output_index, argument_index in enumerate(SPEC[slot]["inplace"], start=SPEC[slot]["n_out"]):
        updated_state = outputs[state_output_index]
        state_metric = metrics[state_output_index]
        inplace_state.append(
            {
                "argument_index": argument_index,
                "returned_same_tensor": updated_state is call_args[argument_index],
                "matches_reference": "error" not in state_metric,
            }
        )
    return bool(ok), metrics, inplace_state


def _case_result(slot, fn, args, name, category):
    try:
        passed, metrics, inplace_state = _evaluate_official_case(slot, fn, args)
        for state in inplace_state:
            if not state["returned_same_tensor"]:
                passed = False
                metrics.append(
                    {"error": f"in-place argument {state['argument_index']} was not represented by the same tensor"}
                )
            if state["matches_reference"] is False:
                passed = False
        return {
            "case": name,
            "category": category,
            "passed": passed,
            "metrics": metrics,
            "in_place_state": inplace_state,
        }
    except Exception as exc:
        return {
            "case": name,
            "category": category,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def run_official_validation(repo_root=ROOT, submission_dir=None):
    """Run CHECK_SHAPES, BENCH_SHAPES, and evaluator-recorded real activations."""
    import torch

    from gdnbench import baseline_slots, load_dims
    from gdnbench.config import model_path
    from gdnbench.e2e_bench import eval_token_ids
    from gdnbench.kernel_bench import (
        BENCH_SHAPES,
        CHECK_SHAPES,
        LayerParams,
        SLOT_NAMES,
        make_inputs,
        record_real_inputs,
        shape_str,
    )
    from gdnbench.slots import load_submission
    from gdnbench.weights import load_weights
    from gdnbench.backbone import SlotBackbone

    submission_dir = submission_dir or os.path.join(repo_root, "my_submission")
    model_dir = model_path()
    dims = load_dims(model_dir)
    weights = load_weights(model_dir)
    base = SlotBackbone(weights, dims, baseline_slots())
    params = LayerParams(base.model)
    real_inputs = record_real_inputs(base.model, eval_token_ids(2, 300))
    submission = load_submission(submission_dir)
    del base, weights
    torch.cuda.empty_cache()
    results = {}

    for slot in SLOT_NAMES:
        fn = getattr(submission.slots, slot)
        cases = []
        for category, shapes in (("check_shape", CHECK_SHAPES[slot]), ("benchmark_shape", BENCH_SHAPES[slot])):
            for index, shape in enumerate(shapes):
                args = make_inputs(slot, shape, params, seed=100 + index)
                cases.append(_case_result(slot, fn, args, shape_str(shape), category))
        for index, cpu_args in enumerate(real_inputs.get(slot, [])):
            args = tuple(value.cuda() if isinstance(value, torch.Tensor) else value for value in cpu_args)
            cases.append(_case_result(slot, fn, args, f"real_activation_{index}", "real_activation"))
        results[slot] = {
            "passed": bool(cases) and all(case["passed"] for case in cases),
            "cases": cases,
        }

    return results


def measure_first_call(fn, args):
    """Measure cold and warmed host wall time; their difference estimates first-call compilation overhead."""
    import time
    import torch

    from gdnbench.kernel_bench import clone_args

    measurements = []
    for _ in range(2):
        call_args = clone_args(args)
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = fn(*call_args)
        torch.cuda.synchronize()
        measurements.append((time.perf_counter() - start) * 1000.0)
        del output, call_args
    return {
        "cold_first_call_wall_ms": measurements[0],
        "warmed_call_wall_ms": measurements[1],
        "estimated_compilation_overhead_ms": max(0.0, measurements[0] - measurements[1]),
        "estimate_note": "Cold-minus-warmed host wall time; includes measurement noise and is not a pure compiler timer.",
    }


def measure_peak_memory(fn, args, device):
    import gc
    import torch

    from gdnbench.kernel_bench import clone_args

    call_args = clone_args(args)
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = torch.cuda.memory_allocated(device)
    baseline_reserved = torch.cuda.memory_reserved(device)
    output = fn(*call_args)
    torch.cuda.synchronize(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    del output, call_args
    return {
        "peak_extra_allocated_bytes": max(0, int(peak_allocated - baseline_allocated)),
        "peak_extra_reserved_bytes": max(0, int(peak_reserved - baseline_reserved)),
    }


def _kernel_throughput(slot, shape, latency_ms):
    if slot in ("conv1d_prefill", "gdn_prefill"):
        work_items, unit = shape[0] * shape[1], "tokens"
    elif slot in ("conv1d_decode", "gdn_decode"):
        work_items, unit = shape, "sequences"
    else:
        work_items, unit = shape, "rows"
    return {
        "work_items": work_items,
        "unit": unit,
        "work_items_per_second": work_items / (latency_ms / 1000.0),
    }


def run_official_benchmark(repo_root=ROOT, submission_dir=None, quick=False):
    """Correctness-gate official shape benchmarks and collect timing, cold-call, and memory data."""
    import torch

    from gdnbench import baseline_slots, load_dims
    from gdnbench.config import model_path
    from gdnbench.kernel_bench import (
        BENCH_SHAPES,
        CHECK_SHAPES,
        LayerParams,
        SLOT_NAMES,
        L2Flush,
        Spin,
        make_inputs,
        shape_str,
        time_shape,
    )
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import eval_token_ids
    from gdnbench.kernel_bench import record_real_inputs
    from gdnbench.slots import load_submission
    from gdnbench.weights import load_weights

    submission_dir = submission_dir or os.path.join(repo_root, "my_submission")
    model_dir = model_path()
    dims = load_dims(model_dir)
    weights = load_weights(model_dir)
    base_model = SlotBackbone(weights, dims, baseline_slots())
    params = LayerParams(base_model.model)
    real_inputs = record_real_inputs(base_model.model, eval_token_ids(2, 300))
    submission = load_submission(submission_dir)
    del base_model, weights
    torch.cuda.empty_cache()
    flush, spin = L2Flush(), Spin(1.0)
    device = torch.cuda.current_device()
    base_slots = baseline_slots()
    kernel_results = {}

    for slot in SLOT_NAMES:
        fn = getattr(submission.slots, slot)
        baseline_fn = getattr(base_slots, slot)
        compilation_by_shape = {}
        for index, shape in enumerate(BENCH_SHAPES[slot]):
            shape_key = shape_str(shape)
            args = make_inputs(slot, shape, params, seed=1000 + index)
            try:
                compilation_by_shape[shape_key] = measure_first_call(fn, args)
            except Exception as exc:
                compilation_by_shape[shape_key] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }

        shape_results = []
        slot_cases = []
        for category, shapes in (("check_shape", CHECK_SHAPES[slot]), ("benchmark_shape", BENCH_SHAPES[slot])):
            for index, shape in enumerate(shapes):
                args = make_inputs(slot, shape, params, seed=100 + index)
                slot_cases.append(_case_result(slot, fn, args, shape_str(shape), category))
        for index, cpu_args in enumerate(real_inputs.get(slot, [])):
            args = tuple(value.cuda() if isinstance(value, torch.Tensor) else value for value in cpu_args)
            slot_cases.append(_case_result(slot, fn, args, f"real_activation_{index}", "real_activation"))

        slot_passed = bool(slot_cases) and all(case["passed"] for case in slot_cases)
        for index, shape in enumerate(BENCH_SHAPES[slot]):
            entry = {"shape": shape_str(shape), "correctness_passed": slot_cases[
                len(CHECK_SHAPES[slot]) + index
            ]["passed"]}
            if not slot_passed:
                entry["error"] = "Official kernel correctness checks failed; timing skipped."
                shape_results.append(entry)
                continue
            try:
                args = make_inputs(slot, shape, params, seed=1000 + index)
                compilation = compilation_by_shape[shape_str(shape)]
                entry["compilation"] = compilation
                if "error" in compilation:
                    entry["error"] = "Cold first-call measurement failed."
                    shape_results.append(entry)
                    continue
                entry["memory"] = {
                    "reference": measure_peak_memory(baseline_fn, args, device),
                    "custom": measure_peak_memory(fn, args, device),
                }
                timing, timing_error = time_shape(
                    slot, fn, baseline_fn, shape, params, flush, spin, quick=quick
                )
                if timing_error:
                    entry["error"] = timing_error
                else:
                    reference_timing = timing["baseline"]
                    custom_timing = timing["submission"]
                    entry["timing"] = {
                        "reference_median_ms": reference_timing["median_ms"],
                        "reference_mean_ms": reference_timing["mean_ms"],
                        "reference_p95_ms": reference_timing["p95_ms"],
                        "reference_min_ms": reference_timing["min_ms"],
                        "reference_max_ms": reference_timing["max_ms"],
                        "custom_median_ms": custom_timing["median_ms"],
                        "custom_mean_ms": custom_timing["mean_ms"],
                        "custom_p95_ms": custom_timing["p95_ms"],
                        "custom_min_ms": custom_timing["min_ms"],
                        "custom_max_ms": custom_timing["max_ms"],
                        "speedup": reference_timing["median_ms"] / custom_timing["median_ms"],
                        "repetitions": reference_timing["reps"],
                        "method": "gdnbench.kernel_bench.time_shape (interleaved CUDA-event timing)",
                    }
                    entry["throughput"] = {
                        "reference": _kernel_throughput(
                            slot, shape, reference_timing["median_ms"]
                        ),
                        "custom": _kernel_throughput(
                            slot, shape, custom_timing["median_ms"]
                        ),
                    }
                shape_results.append(entry)
                del args
                torch.cuda.empty_cache()
            except Exception as exc:
                shape_results.append(
                    {
                        **entry,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )
        kernel_results[slot] = {
            "passed": slot_passed,
            "correctness_cases": slot_cases,
            "shapes": shape_results,
        }

    torch.cuda.empty_cache()
    shape_count = sum(len(result["shapes"]) for result in kernel_results.values())
    shape_failures = sum(
        1 for result in kernel_results.values()
        for shape in result["shapes"]
        if shape.get("error")
    )
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PASS" if shape_count and not shape_failures
        and all(result["passed"] for result in kernel_results.values()) else "FAIL",
        "gpu": torch.cuda.get_device_name(device),
        "method": {
            "execution_timing": "Official gdnbench interleaved baseline/submission CUDA-event timing.",
            "warmup": "The evaluator timing helper performs two warm-up calls and three estimate calls per candidate.",
            "compilation": "Cold first-call overhead is measured separately; it includes host launch and GPU execution.",
            "memory": "Peak allocated/reserved memory growth per call, measured after correctness inputs are allocated.",
        },
        "summary": {
            "kernels": len(kernel_results),
            "shapes": shape_count,
            "shape_errors": shape_failures,
        },
        "kernels": kernel_results,
    }
