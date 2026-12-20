"""Shared profiling and launch-configuration tuning helpers for the five Triton slots."""
import contextlib
import importlib
import os

from scripts.l4_pipeline import (
    ROOT,
    measure_first_call,
    measure_peak_memory,
    timestamp_utc,
)


SLOT_ORDER = (
    "gdn_prefill",
    "gdn_decode",
    "gated_rmsnorm",
    "conv1d_prefill",
    "conv1d_decode",
)

MODULE_FOR_SLOT = {
    slot: f"kernels.{slot}"
    for slot in SLOT_ORDER
}


def _ceildiv(value, divisor):
    return (value + divisor - 1) // divisor


def _grid_gated_rmsnorm(grid, args, kwargs):
    rows = args[4]
    return (_ceildiv(rows, kwargs["BLOCK_R"]),)


def _grid_conv_prefill(grid, args, kwargs):
    x = args[0]
    T, C = args[5:7]
    return (_ceildiv(C, kwargs["BLOCK_C"]), _ceildiv(T, kwargs["CHUNK_T"]), x.shape[0])


def _grid_conv_decode_single(grid, args, kwargs):
    C = args[5]
    return (_ceildiv(C, kwargs["BLOCK_C"]), 1)


def _grid_conv_decode_batch(grid, args, kwargs):
    B, C = args[4:6]
    return (_ceildiv(C, kwargs["BLOCK_C"]), _ceildiv(B, kwargs["BLOCK_B"]))


def _grid_gdn_decode(grid, args, kwargs):
    qkv, A_log = args[0], args[3]
    D = kwargs["D"]
    return (qkv.shape[0] * A_log.numel(), _ceildiv(D, kwargs["BLOCK_V"]))


def _grid_gdn_prefill_h(grid, args, kwargs):
    return (grid[0], _ceildiv(kwargs["D"], kwargs["BLOCK_V"]))


def _grid_gdn_prefill_o(grid, args, kwargs):
    return (grid[0], grid[1], _ceildiv(kwargs["D"], kwargs["BLOCK_V"]))


GRID_ADJUSTERS = {
    ("gated_rmsnorm", "_gated_rmsnorm_kernel"): _grid_gated_rmsnorm,
    ("conv1d_prefill", "_conv1d_prefill_k4_kernel"): _grid_conv_prefill,
    ("conv1d_decode", "_conv1d_decode_k4_kernel"): _grid_conv_decode_single,
    ("conv1d_decode", "_conv1d_decode_k4_batch_kernel"): _grid_conv_decode_batch,
    ("gdn_decode", "_gdn_decode_kernel"): _grid_gdn_decode,
    ("gdn_prefill", "_chunk_fwd_h_kernel"): _grid_gdn_prefill_h,
    ("gdn_prefill", "_chunk_fwd_o_kernel"): _grid_gdn_prefill_o,
}


class _KernelLaunchProxy:
    def __init__(self, kernel, overrides, grid_adjuster):
        self._kernel = kernel
        self._overrides = overrides
        self._grid_adjuster = grid_adjuster

    def __getitem__(self, grid):
        original_grid = tuple(grid)

        def launch(*args, **kwargs):
            options = dict(kwargs)
            options.update(self._overrides)
            actual_grid = self._grid_adjuster(original_grid, args, options)
            return self._kernel[actual_grid](*args, **options)

        return launch


@contextlib.contextmanager
def apply_launch_overrides(slot, overrides):
    """Temporarily override JIT launch constants without changing submission wrappers."""
    from unittest.mock import patch

    with contextlib.ExitStack() as stack:
        module = importlib.import_module(MODULE_FOR_SLOT[slot])
        for kernel_name, kernel_overrides in overrides.items():
            grid_adjuster = GRID_ADJUSTERS.get((slot, kernel_name), lambda grid, _args, _kwargs: grid)
            kernel = getattr(module, kernel_name)
            proxy = _KernelLaunchProxy(kernel, kernel_overrides, grid_adjuster)
            stack.enter_context(patch.object(module, kernel_name, proxy))
        yield


def default_launch_configuration(slot, shape, params):
    if slot == "gated_rmsnorm":
        rows = shape
        if rows <= 64:
            block_r, warps = 2, 1
        elif rows <= 8192:
            block_r, warps = 16, 4
        elif rows <= 131072:
            block_r, warps = 16, 2
        else:
            block_r, warps = 1, 4
        return {"BLOCK_R": block_r, "BLOCK_D": 1 << (params.D - 1).bit_length(), "num_warps": warps}
    if slot == "conv1d_prefill":
        batch, length = shape
        return {
            "CHUNK_T": 32,
            "BLOCK_C": 128,
            "num_warps": 2 if batch * length <= 256 else 4,
        }
    if slot == "conv1d_decode":
        batch = shape
        if batch == 1:
            return {"BLOCK_C": 128, "num_warps": 1}
        if batch <= 32:
            return {"BLOCK_C": 256, "BLOCK_B": 1, "num_warps": 2}
        return {"BLOCK_C": 64, "BLOCK_B": 4, "num_warps": 1}
    if slot == "gdn_decode":
        return {"BLOCK_V": 32, "num_warps": 4 if shape <= 64 else 2}
    if slot == "gdn_prefill":
        return {
            "CHUNK": 64,
            "BLOCK_V": 32,
            "forward_h": {"num_warps": 4, "num_stages": 1},
            "forward_o": {"num_warps": 4, "num_stages": 2},
        }
    raise KeyError(slot)


def candidate_configurations(slot, shape, params=None):
    """Small deterministic candidate set; candidates are applied per benchmark shape."""
    def candidate(name, overrides):
        return {"name": name, "launch_overrides": overrides}

    choices = [candidate("wrapper-default", {})]
    if slot == "gated_rmsnorm":
        rows = shape
        if rows <= 64:
            variants = ((1, 1), (4, 1), (2, 2))
        elif rows <= 8192:
            variants = ((8, 4), (32, 4), (16, 2))
        elif rows <= 131072:
            variants = ((8, 2), (32, 2), (16, 4))
        else:
            variants = ((2, 4), (1, 2), (1, 8))
        for block_r, warps in variants:
            choices.append(candidate(
                f"BLOCK_R={block_r},warps={warps}",
                {"_gated_rmsnorm_kernel": {"BLOCK_R": block_r, "num_warps": warps}},
            ))
    elif slot == "conv1d_prefill":
        variants = (
            (64, 32, 4, 1),
            (256, 32, 4, 1),
            (128, 16, 4, 1),
            (128, 64, 4, 1),
            (128, 32, 2, 1),
            (128, 32, 4, 2),
        )
        for block_c, chunk_t, warps, stages in variants:
            choices.append(candidate(
                f"BLOCK_C={block_c},CHUNK_T={chunk_t},warps={warps},stages={stages}",
                {
                    "_conv1d_prefill_k4_kernel": {
                        "BLOCK_C": block_c,
                        "CHUNK_T": chunk_t,
                        "num_warps": warps,
                        "num_stages": stages,
                    }
                },
            ))
    elif slot == "conv1d_decode":
        batch = shape
        if batch == 1:
            variants = ((64, 1, 1), (256, 1, 2), (128, 1, 2))
            for block_c, warps, stages in variants:
                choices.append(candidate(
                    f"BLOCK_C={block_c},warps={warps},stages={stages}",
                    {"_conv1d_decode_k4_kernel": {
                        "BLOCK_C": block_c, "num_warps": warps, "num_stages": stages
                    }},
                ))
        else:
            variants = ((128, 1, 2, 1), (256, 2, 2, 1), (64, 4, 2, 1), (128, 4, 4, 2))
            for block_c, block_b, warps, stages in variants:
                choices.append(candidate(
                    f"BLOCK_C={block_c},BLOCK_B={block_b},warps={warps},stages={stages}",
                    {"_conv1d_decode_k4_batch_kernel": {
                        "BLOCK_C": block_c,
                        "BLOCK_B": block_b,
                        "num_warps": warps,
                        "num_stages": stages,
                    }},
                ))
    elif slot == "gdn_decode":
        dim = params.D if params is not None else 128
        for block_v, warps, stages in (
            (16, 4, 1),
            (32, 2, 1),
            (32, 4, 2),
            (64, 4, 1),
        ):
            if block_v <= dim and dim % block_v == 0:
                choices.append(candidate(
                    f"BLOCK_V={block_v},warps={warps},stages={stages}",
                    {"_gdn_decode_kernel": {
                        "BLOCK_V": block_v, "num_warps": warps, "num_stages": stages
                    }},
                ))
    elif slot == "gdn_prefill":
        dim = params.D if params is not None else 128
        variants = (
            (16, 4, 1, 2),
            (64, 4, 1, 2),
            (32, 2, 1, 2),
            (32, 4, 2, 3),
        )
        for block_v, warps, h_stages, o_stages in variants:
            if block_v <= dim and dim % block_v == 0:
                choices.append(candidate(
                    f"BLOCK_V={block_v},warps={warps},h_stages={h_stages},o_stages={o_stages}",
                    {
                        "_chunk_fwd_h_kernel": {
                            "BLOCK_V": block_v,
                            "num_warps": warps,
                            "num_stages": h_stages,
                        },
                        "_chunk_fwd_o_kernel": {
                            "BLOCK_V": block_v,
                            "num_warps": warps,
                            "num_stages": o_stages,
                        },
                    },
                ))
    else:
        raise KeyError(slot)
    return choices


def load_benchmark_context(repo_root=ROOT, submission_dir=None):
    """Load official baseline/submission, model parameters, shapes, and recorded real activations."""
    import torch

    from gdnbench import baseline_slots, load_dims
    from gdnbench.backbone import SlotBackbone
    from gdnbench.config import model_path
    from gdnbench.e2e_bench import eval_token_ids
    from gdnbench.kernel_bench import LayerParams, record_real_inputs
    from gdnbench.slots import load_submission
    from gdnbench.timing import L2Flush, Spin
    from gdnbench.weights import load_weights

    submission_dir = submission_dir or os.path.join(repo_root, "my_submission")
    model_dir = model_path()
    dims = load_dims(model_dir)
    weights = load_weights(model_dir)
    base_model = SlotBackbone(weights, dims, baseline_slots())
    params = LayerParams(base_model.model)
    real_inputs = record_real_inputs(base_model.model, eval_token_ids(2, 300))
    submission = load_submission(submission_dir)
    base_slots = baseline_slots()
    del base_model, weights
    torch.cuda.empty_cache()
    context = {
        "torch": torch,
        "params": params,
        "real_inputs": real_inputs,
        "submission": submission,
        "base_slots": base_slots,
        "flush": L2Flush(),
        "spin": Spin(1.0),
        "device": torch.cuda.current_device(),
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
    }
    return context


def _make_case_list(slot, params, real_inputs, target_shape=None, target_seed=None):
    from gdnbench.kernel_bench import BENCH_SHAPES, CHECK_SHAPES, make_inputs, shape_str

    cases = []
    for index, shape in enumerate(CHECK_SHAPES[slot]):
        cases.append((f"check_shape:{shape_str(shape)}", make_inputs(slot, shape, params, 100 + index)))
    if target_shape is None:
        shapes = BENCH_SHAPES[slot]
    else:
        shapes = [target_shape]
    for index, shape in enumerate(shapes):
        if target_shape is None:
            seed = 100 + len(CHECK_SHAPES[slot]) + index
        else:
            target_index = BENCH_SHAPES[slot].index(target_shape)
            seed = target_seed if target_seed is not None else 100 + len(CHECK_SHAPES[slot]) + target_index
        cases.append((f"benchmark_shape:{shape_str(shape)}", make_inputs(slot, shape, params, seed)))
    for index, cpu_args in enumerate(real_inputs.get(slot, [])):
        args = tuple(value.cuda() if hasattr(value, "cuda") else value for value in cpu_args)
        cases.append((f"real_activation:{index}", args))
    return cases


def _check_case(fn, slot, args, name):
    import traceback

    from gdnbench.kernel_bench import check_case

    try:
        passed, metrics = check_case(fn, slot, args)
        return {"case": name, "passed": passed, "metrics": metrics}
    except Exception as exc:
        return {
            "case": name,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _work_items(slot, shape):
    if slot in ("conv1d_prefill", "gdn_prefill"):
        batch, length = shape
        return batch * length, "tokens/second"
    if slot in ("conv1d_decode", "gdn_decode"):
        return shape, "sequences/second"
    return shape, "rows/second"


def _throughput(slot, shape, median_ms):
    work_items, unit = _work_items(slot, shape)
    return {
        "work_items": work_items,
        "unit": unit,
        "work_items_per_second": work_items / (median_ms / 1000.0),
    }


def candidate_correctness_passed(cases):
    return bool(cases) and all(case.get("passed", False) for case in cases)


def select_fastest_candidate(candidates):
    eligible = [
        candidate for candidate in candidates
        if candidate.get("correctness_passed")
        and "timing" in candidate
        and "error" not in candidate
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda candidate: candidate["timing"]["custom_median_ms"])


def _shape_metadata(slot, shape, params, seed):
    from gdnbench.kernel_bench import make_inputs, reference_outputs, shape_str

    args = make_inputs(slot, shape, params, seed)
    expected = reference_outputs(slot, args)
    return {
        "shape": shape_str(shape),
        "input_dtypes": [str(value.dtype) for value in args if hasattr(value, "dtype")],
        "expected_output_shapes": [list(value.shape) for value in expected],
        "expected_output_dtypes": [str(value.dtype) for value in expected],
    }, args


def _latency_and_memory(slot, fn, baseline_fn, shape, params, context, quick, seed):
    from gdnbench.kernel_bench import time_shape

    metadata, args = _shape_metadata(slot, shape, params, seed)
    memory = {
        "reference": measure_peak_memory(baseline_fn, args, context["device"]),
        "custom": measure_peak_memory(fn, args, context["device"]),
    }
    timing, error = time_shape(
        slot,
        fn,
        baseline_fn,
        shape,
        params,
        context["flush"],
        context["spin"],
        quick,
    )
    if error:
        return {**metadata, "memory": memory, "error": error}
    reference = timing["baseline"]
    custom = timing["submission"]
    return {
        **metadata,
        "timing": {
            "reference_median_ms": reference["median_ms"],
            "reference_mean_ms": reference["mean_ms"],
            "reference_p95_ms": reference["p95_ms"],
            "reference_min_ms": reference["min_ms"],
            "reference_max_ms": reference["max_ms"],
            "custom_median_ms": custom["median_ms"],
            "custom_mean_ms": custom["mean_ms"],
            "custom_p95_ms": custom["p95_ms"],
            "custom_min_ms": custom["min_ms"],
            "custom_max_ms": custom["max_ms"],
            "speedup": reference["median_ms"] / custom["median_ms"],
            "repetitions": reference["reps"],
            "method": "gdnbench.kernel_bench.time_shape with interleaved CUDA events",
        },
        "throughput": _throughput(slot, shape, custom["median_ms"]),
        "memory": memory,
    }


def _candidate_shape_cases(slot, fn, shape, params, real_inputs, candidate_overrides):
    from gdnbench.kernel_bench import BENCH_SHAPES
    from gdnbench.settings import CHECK_SHAPES

    target_index = BENCH_SHAPES[slot].index(shape)
    target_seed = 100 + len(CHECK_SHAPES[slot]) + target_index
    cases = _make_case_list(slot, params, real_inputs, target_shape=shape, target_seed=target_seed)
    output = []
    with apply_launch_overrides(slot, candidate_overrides):
        for name, args in cases:
            output.append(_check_case(fn, slot, args, name))
    return output


def run_profile(context, quick=False):
    """Profile wrapper-default configurations with official correctness and timing utilities."""
    import traceback

    from gdnbench.kernel_bench import (
        BENCH_SHAPES,
        CHECK_SHAPES,
        make_inputs,
        shape_str,
    )

    results = {}
    for slot in SLOT_ORDER:
        fn = getattr(context["submission"].slots, slot)
        baseline_fn = getattr(context["base_slots"], slot)
        params = context["params"]
        compile_by_shape = {}
        for index, shape in enumerate(BENCH_SHAPES[slot]):
            key = shape_str(shape)
            try:
                args = make_inputs(slot, shape, params, seed=1000 + index)
                compile_by_shape[key] = measure_first_call(fn, args)
            except Exception as exc:
                compile_by_shape[key] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }

        correctness_cases = []
        all_shapes = CHECK_SHAPES[slot] + BENCH_SHAPES[slot]
        for index, shape in enumerate(all_shapes):
            args = make_inputs(slot, shape, params, seed=100 + index)
            correctness_cases.append(
                _check_case(fn, slot, args, f"shape:{shape_str(shape)}")
            )
        for index, cpu_args in enumerate(context["real_inputs"].get(slot, [])):
            args = tuple(value.cuda() if hasattr(value, "cuda") else value for value in cpu_args)
            correctness_cases.append(
                _check_case(fn, slot, args, f"real_activation:{index}")
            )
        slot_passed = bool(correctness_cases) and all(case["passed"] for case in correctness_cases)

        shapes = []
        for index, shape in enumerate(BENCH_SHAPES[slot]):
            key = shape_str(shape)
            entry = {
                "launch_configuration": default_launch_configuration(slot, shape, params),
                "compilation": compile_by_shape[key],
            }
            if not slot_passed:
                entry["error"] = "Default kernel failed official correctness; latency profiling skipped."
                shapes.append({"shape": key, **entry})
                continue
            if "error" in compile_by_shape[key]:
                entry["error"] = "Cold first-call measurement failed."
                shapes.append({"shape": key, **entry})
                continue
            try:
                measured = _latency_and_memory(
                    slot, fn, baseline_fn, shape, params, context, quick, seed=2000 + index
                )
                shapes.append({**measured, **entry})
                context["torch"].cuda.empty_cache()
            except Exception as exc:
                shapes.append({
                    "shape": key,
                    **entry,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
        results[slot] = {
            "status": "PASS" if slot_passed and all("error" not in shape for shape in shapes) else "FAIL",
            "correctness_cases": correctness_cases,
            "shapes": shapes,
        }

    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PASS" if all(value["status"] == "PASS" for value in results.values()) else "FAIL",
        "gpu": context["gpu"],
        "seed_policy": "Evaluator CHECK/BENCH seeds 100+j; profile cold inputs use 1000+j and memory inputs 2000+j.",
        "timing_method": "Official gdnbench.kernel_bench.time_shape interleaved CUDA-event timing.",
        "warmup_method": "Official timing helper performs two warm-up calls and three estimate calls per candidate.",
        "compilation_method": "Cold first-call wall time and warmed call are reported separately; their difference is an estimate, not a pure compiler timer.",
        "memory_method": "Peak allocated/reserved GPU memory growth measured per call after input allocation.",
        "kernels": results,
    }


def run_autotune(context, quick=False):
    """Sweep fixed candidate launch configurations; only correctness-passing candidates are timed."""
    import traceback

    from gdnbench.kernel_bench import BENCH_SHAPES, make_inputs, shape_str

    params = context["params"]
    tuned = {}
    total_candidates = 0
    passing_candidates = 0
    for slot in SLOT_ORDER:
        fn = getattr(context["submission"].slots, slot)
        baseline_fn = getattr(context["base_slots"], slot)
        shape_results = []
        for shape_index, shape in enumerate(BENCH_SHAPES[slot]):
            candidate_results = []
            candidates = candidate_configurations(slot, shape, params)
            for candidate in candidates:
                total_candidates += 1
                overrides = candidate["launch_overrides"]
                result = {
                    "candidate": candidate["name"],
                    "launch_overrides": overrides,
                }
                try:
                    args = make_inputs(
                        slot, shape, params, seed=3000 + shape_index
                    )
                    with apply_launch_overrides(slot, overrides):
                        result["compilation"] = measure_first_call(fn, args)
                    result["correctness_cases"] = _candidate_shape_cases(
                        slot, fn, shape, params, context["real_inputs"], overrides
                    )
                    result["correctness_passed"] = candidate_correctness_passed(
                        result["correctness_cases"]
                    )
                    if result["correctness_passed"]:
                        passing_candidates += 1
                        with apply_launch_overrides(slot, overrides):
                            measured = _latency_and_memory(
                                slot,
                                fn,
                                baseline_fn,
                                shape,
                                params,
                                context,
                                quick,
                                seed=4000 + shape_index,
                            )
                        result.update(measured)
                        context["torch"].cuda.empty_cache()
                    else:
                        result["rejected_reason"] = (
                            "At least one official tolerance, shape/dtype, finite, or input-preservation check failed."
                        )
                except Exception as exc:
                    result["correctness_passed"] = False
                    result["error"] = f"{type(exc).__name__}: {exc}"
                    result["traceback"] = traceback.format_exc()
                candidate_results.append(result)

            recommendation = None
            best = select_fastest_candidate(candidate_results)
            if best is not None:
                recommendation = {
                    "candidate": best["candidate"],
                    "launch_overrides": best["launch_overrides"],
                    "custom_median_ms": best["timing"]["custom_median_ms"],
                    "speedup": best["timing"]["speedup"],
                    "note": "Recommendation only; production kernel defaults were not modified.",
                }
            shape_results.append({
                "shape": shape_str(shape),
                "candidates": candidate_results,
                "recommended_configuration": recommendation,
            })
        tuned[slot] = {"shapes": shape_results}

    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PASS" if passing_candidates and all(
            all(item["recommended_configuration"] is not None for item in kernel["shapes"])
            for kernel in tuned.values()
        ) else "FAIL",
        "gpu": context["gpu"],
        "seed_policy": "Fixed official-shape inputs; candidate inputs use deterministic per-shape seeds.",
        "correctness_method": "Every candidate is checked against reference on all CHECK_SHAPES, its target BENCH_SHAPE, and recorded real activations using official gdnbench.kernel_bench.check_case and TOLERANCES.",
        "timing_method": "Only passing candidates are timed with official gdnbench.kernel_bench.time_shape.",
        "candidate_scope": "Controlled, deterministic candidate lists; recommendations are per-shape and are not written into kernels.",
        "summary": {
            "candidates_total": total_candidates,
            "candidates_correctness_passed": passing_candidates,
            "shapes": sum(len(kernel["shapes"]) for kernel in tuned.values()),
        },
        "kernels": tuned,
    }


def build_pending_report(environment, task, reason=None):
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PENDING",
        "gpu_execution_status": "PENDING",
        "environment": environment,
        "method": task,
        "results": {},
        "blockers": environment.get("blockers", []),
        "reason": reason or "A ready CUDA/Triton environment and complete model weights are required.",
    }
