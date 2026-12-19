#!/usr/bin/env python3
"""Compare the custom and reference Backbones on the official E2E development set."""
import argparse
import json
import math
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gdnbench.settings import E2E_KL_MAX, E2E_TOP1_MIN
from scripts.l4_pipeline import (
    REPORT_DIR,
    collect_environment,
    readiness_blockers,
    timestamp_utc,
    write_json_report,
)


DEFAULT_REPORT = os.path.join(REPORT_DIR, "backbone_e2e_correctness.json")
ENVIRONMENT_REPORT = os.path.join(REPORT_DIR, "l4_environment.json")
DEV_TEST_SET = os.path.join(ROOT, "data", "dev_test_set.json")


def expected_batch_count(test_set_path=None):
    with open(test_set_path or DEV_TEST_SET, encoding="utf-8") as stream:
        return len(json.load(stream)["batches"])


def _finite_number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _logit_record(reference_logits, custom_logits):
    import torch

    from gdnbench.e2e_bench import _compare

    tie_aware, strict, kl, custom_finite = _compare(
        reference_logits, custom_logits, reference_logits.shape[-1]
    )
    reference_finite = bool(torch.isfinite(reference_logits.float()).all())
    finite = bool(custom_finite and reference_finite)
    difference = custom_logits.float() - reference_logits.float()
    abs_error = difference.abs()
    scale = reference_logits.float().abs().amax(dim=-1).clamp_min(1e-30)
    max_abs_by_sequence = abs_error.amax(dim=-1)
    max_rel_by_sequence = abs_error.amax(dim=-1) / scale
    return {
        "tie_aware": tie_aware.detach(),
        "strict": strict.detach(),
        "kl": kl.detach(),
        "finite": finite,
        "max_abs_by_sequence": max_abs_by_sequence.detach(),
        "max_rel_by_sequence": max_rel_by_sequence.detach(),
    }


def _summarize_logit_records(records):
    import torch

    if not records:
        return {
            "positions": 0,
            "top1_agreement": None,
            "top1_strict": None,
            "mean_kl": None,
            "max_kl": None,
            "finite": False,
            "max_abs_error": None,
            "max_relative_error": None,
            "passed": False,
        }

    tie_aware = torch.cat([record["tie_aware"].reshape(-1) for record in records]).float()
    strict = torch.cat([record["strict"].reshape(-1) for record in records]).float()
    kls = torch.cat([record["kl"].reshape(-1) for record in records])
    max_abs = torch.cat([record["max_abs_by_sequence"].reshape(-1) for record in records])
    max_relative = torch.cat([record["max_rel_by_sequence"].reshape(-1) for record in records])
    finite = all(record["finite"] for record in records)
    mean_kl = kls.mean().item()
    top1 = tie_aware.mean().item()
    return {
        "positions": int(tie_aware.numel()),
        "top1_agreement": top1,
        "top1_strict": strict.mean().item(),
        "mean_kl": _finite_number(mean_kl),
        "max_kl": _finite_number(kls.max().item()),
        "finite": finite,
        "max_abs_error": _finite_number(max_abs.max().item()),
        "max_relative_error": _finite_number(max_relative.max().item()),
        "passed": bool(finite and math.isfinite(mean_kl)
                       and top1 >= E2E_TOP1_MIN and mean_kl <= E2E_KL_MAX),
    }


def compare_logits(reference_logits, custom_logits):
    """Return logit diagnostics using the official tie-aware comparator and thresholds."""
    return _summarize_logit_records([_logit_record(reference_logits, custom_logits)])


def cache_layout_errors(cache, dims, batch, max_len, expected_length, dtype, check_unused_tail=True):
    """Check cache metadata, per-layer tensor shapes/dtypes, finiteness, and cleared unused KV capacity."""
    import torch

    errors = []
    if cache is None:
        return ["cache is missing"]
    for field, expected in (
        ("batch", batch),
        ("max_len", max_len),
        ("length", expected_length),
    ):
        actual = getattr(cache, field, None)
        if actual != expected:
            errors.append(f"cache.{field}: got {actual!r}, expected {expected!r}")

    expected_keys = {
        "conv": set(dims.gdn_layers),
        "ssm": set(dims.gdn_layers),
        "k": set(dims.attn_layers),
        "v": set(dims.attn_layers),
    }
    expected_shapes = {
        "conv": lambda: (batch, dims.conv_dim, dims.conv_k),
        "ssm": lambda: (batch, dims.lin_heads, dims.lin_dk, dims.lin_dv),
        "k": lambda: (batch, dims.n_kv_heads, max_len, dims.head_dim),
        "v": lambda: (batch, dims.n_kv_heads, max_len, dims.head_dim),
    }
    for group, keys in expected_keys.items():
        tensors = getattr(cache, group, None)
        if not isinstance(tensors, dict):
            errors.append(f"cache.{group} is not a layer-to-tensor mapping")
            continue
        if set(tensors) != keys:
            errors.append(f"cache.{group} layer keys: got {sorted(tensors)}, expected {sorted(keys)}")
        for layer, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                errors.append(f"cache.{group}[{layer}] is not a tensor")
                continue
            expected_shape = expected_shapes[group]()
            if tuple(tensor.shape) != expected_shape:
                errors.append(
                    f"cache.{group}[{layer}] shape: got {tuple(tensor.shape)}, expected {expected_shape}"
                )
            expected_dtype = torch.float32 if group == "ssm" else dtype
            if tensor.dtype != expected_dtype:
                errors.append(
                    f"cache.{group}[{layer}] dtype: got {tensor.dtype}, expected {expected_dtype}"
                )
            if group in ("k", "v"):
                active = tensor[:, :, :expected_length, :]
                if not bool(torch.isfinite(active.float()).all()):
                    errors.append(f"cache.{group}[{layer}] active range contains NaN/Inf")
                if check_unused_tail and expected_length < max_len:
                    if bool(torch.count_nonzero(tensor[:, :, expected_length:, :])):
                        errors.append(f"cache.{group}[{layer}] unused tail is not zero after reset")
            elif not bool(torch.isfinite(tensor.float()).all()):
                errors.append(f"cache.{group}[{layer}] contains NaN/Inf")
    return errors


def cache_reset_errors(previous_cache, current_cache):
    if current_cache is None:
        return ["prefill did not initialize a cache"]
    errors = []
    if previous_cache is not None:
        if current_cache is previous_cache:
            errors.append("prefill reused the previous cache object")
        if set(_cache_pointers(previous_cache).values()) & set(_cache_pointers(current_cache).values()):
            errors.append("prefill reused tensor storage from the previous cache")
    return errors


def _cache_pointers(cache):
    pointers = {}
    if cache is None:
        return pointers
    for group in ("conv", "ssm", "k", "v"):
        for layer, tensor in getattr(cache, group, {}).items():
            pointers[f"{group}:{layer}"] = tensor.data_ptr()
    return pointers


def _clone_recurrent_state(cache):
    return {
        group: {layer: tensor.detach().clone() for layer, tensor in getattr(cache, group, {}).items()}
        for group in ("conv", "ssm")
    }


def _recurrent_state_changes(before, cache):
    counts = {}
    for group in ("conv", "ssm"):
        current = getattr(cache, group, {})
        changed = sum(
            1 for layer, snapshot in before[group].items()
            if layer in current and not bool((snapshot == current[layer]).all())
        )
        counts[group] = {"tensors": len(before[group]), "changed": changed}
    return counts


def _attention_position_snapshot(cache, dims, position):
    return {
        group: {
            layer: getattr(cache, group)[layer][:, :, position, :].detach().clone()
            for layer in dims.attn_layers
        }
        for group in ("k", "v")
    }


def _decode_cache_errors(cache, dims, batch, max_len, expected_length, pointers, kv_before):
    import torch

    errors = []
    if cache is None:
        return ["cache disappeared during decode"]
    if cache.batch != batch or cache.max_len != max_len or cache.length != expected_length:
        errors.append(
            "decode cache metadata mismatch: "
            f"got batch={cache.batch}, max_len={cache.max_len}, length={cache.length}; "
            f"expected batch={batch}, max_len={max_len}, length={expected_length}"
        )
    if _cache_pointers(cache) != pointers:
        errors.append("a convolution, recurrent-state, or attention KV cache allocation changed during decode")
    position = expected_length - 1
    for layer in dims.attn_layers:
        current_k = cache.k[layer][:, :, position, :]
        current_v = cache.v[layer][:, :, position, :]
        if not bool(torch.isfinite(current_k.float()).all()):
            errors.append(f"cache.k[{layer}] decoded position {position} contains NaN/Inf")
        if not bool(torch.isfinite(current_v.float()).all()):
            errors.append(f"cache.v[{layer}] decoded position {position} contains NaN/Inf")
        key_unchanged = bool(torch.equal(current_k, kv_before["k"][layer]))
        value_unchanged = bool(torch.equal(current_v, kv_before["v"][layer]))
        if key_unchanged and value_unchanged:
            errors.append(f"cache.k/v[{layer}] was not updated at decoded position {position}")
    return errors


def _sync_if_cuda(*tensors):
    import torch

    if any(isinstance(tensor, torch.Tensor) and tensor.is_cuda for tensor in tensors):
        torch.cuda.synchronize()


def _public_position_metrics(record, stage, decode_step=None):
    tie = record["tie_aware"].reshape(-1)
    strict = record["strict"].reshape(-1)
    kls = record["kl"].reshape(-1)
    max_abs = record["max_abs_by_sequence"].reshape(-1)
    max_rel = record["max_rel_by_sequence"].reshape(-1)
    return [
        {
            "stage": stage,
            "decode_step": decode_step,
            "sequence": sequence,
            "top1_agrees": bool(tie[sequence].item()),
            "top1_strict": bool(strict[sequence].item()),
            "kl": _finite_number(kls[sequence].item()),
            "max_abs_error": _finite_number(max_abs[sequence].item()),
            "max_relative_error": _finite_number(max_rel[sequence].item()),
            "finite": record["finite"],
        }
        for sequence in range(tie.numel())
    ]


def run_backbone_pair(reference, custom, test_set, dims, vocab, dtype):
    """Run evaluator-style prefill and teacher-forced decode, with cache checks after each batch."""
    import torch

    batch_results = []
    all_records = []
    cache_errors = []
    cache_counts = {
        "batches_checked": 0,
        "prefill_cache_sets_checked": 0,
        "cache_resets_checked": 0,
        "decode_steps_checked": 0,
        "recurrent_state_tensors": 0,
        "recurrent_state_tensors_changed": 0,
    }

    for batch_index, (prompt, continuation) in enumerate(test_set):
        batch_records = []
        positions = []
        errors = []
        previous_reference_cache = reference.cache
        previous_custom_cache = custom.cache
        prompt_original = prompt.clone()
        continuation_original = continuation.clone()
        batch_size, prompt_length = prompt.shape
        continuation_length = continuation.shape[1]
        max_len = prompt_length + continuation_length
        cache_report = {
            "passed": False,
            "errors": [],
            "decode_steps_checked": 0,
            "state_updates": {},
        }

        try:
            reference_logits = reference.prefill(prompt, max_len)
            _sync_if_cuda(reference_logits)
            if not bool(torch.equal(prompt, prompt_original)):
                errors.append("reference prefill mutated prompt token IDs")
            custom_logits = custom.prefill(prompt, max_len)
            _sync_if_cuda(custom_logits)
            if not bool(torch.equal(prompt, prompt_original)):
                errors.append("custom prefill mutated prompt token IDs")

            for label, previous, current in (
                ("reference", previous_reference_cache, reference.cache),
                ("custom", previous_custom_cache, custom.cache),
            ):
                for error in cache_reset_errors(previous, current):
                    errors.append(f"{label} cache reset: {error}")
                errors.extend(
                    f"{label}: {error}"
                    for error in cache_layout_errors(
                        current, dims, batch_size, max_len, prompt_length, dtype
                    )
                )
            cache_counts["batches_checked"] += 1
            cache_counts["prefill_cache_sets_checked"] += 2
            cache_counts["cache_resets_checked"] += int(previous_reference_cache is not None)
            cache_counts["cache_resets_checked"] += int(previous_custom_cache is not None)

            reference_pointers = _cache_pointers(reference.cache)
            custom_pointers = _cache_pointers(custom.cache)
            if reference.cache is custom.cache:
                errors.append("reference and custom backbones share the same cache object")
            shared_storage = set(reference_pointers.values()) & set(custom_pointers.values())
            if shared_storage:
                errors.append("reference and custom backbones share cache tensor storage")
            reference_state_before = _clone_recurrent_state(reference.cache)
            custom_state_before = _clone_recurrent_state(custom.cache)
            record = _logit_record(reference_logits, custom_logits)
            batch_records.append(record)
            positions.extend(_public_position_metrics(record, "prefill"))

            for decode_step in range(continuation_length - 1):
                token = continuation[:, decode_step]
                token_original = token.clone()
                write_position = prompt_length + decode_step
                reference_kv_before = _attention_position_snapshot(
                    reference.cache, dims, write_position
                )
                custom_kv_before = _attention_position_snapshot(
                    custom.cache, dims, write_position
                )
                reference_logits = reference.decode(token)
                _sync_if_cuda(reference_logits)
                if not bool(torch.equal(token, token_original)):
                    errors.append(f"reference decode step {decode_step} mutated token IDs")
                custom_logits = custom.decode(token)
                _sync_if_cuda(custom_logits)
                if not bool(torch.equal(token, token_original)):
                    errors.append(f"custom decode step {decode_step} mutated token IDs")

                expected_length = prompt_length + decode_step + 1
                errors.extend(
                    f"reference: {error}"
                    for error in _decode_cache_errors(
                        reference.cache, dims, batch_size, max_len, expected_length,
                        reference_pointers, reference_kv_before
                    )
                )
                errors.extend(
                    f"custom: {error}"
                    for error in _decode_cache_errors(
                        custom.cache, dims, batch_size, max_len, expected_length,
                        custom_pointers, custom_kv_before
                    )
                )
                cache_counts["decode_steps_checked"] += 1
                cache_report["decode_steps_checked"] += 1
                record = _logit_record(reference_logits, custom_logits)
                batch_records.append(record)
                positions.extend(_public_position_metrics(record, "decode", decode_step))

            for label, cache in (("reference", reference.cache), ("custom", custom.cache)):
                errors.extend(
                    f"{label}: {error}"
                    for error in cache_layout_errors(
                        cache, dims, batch_size, max_len, prompt_length + continuation_length - 1, dtype
                    )
                )

            reference_changes = _recurrent_state_changes(reference_state_before, reference.cache)
            custom_changes = _recurrent_state_changes(custom_state_before, custom.cache)
            cache_report["state_updates"] = {
                "reference": reference_changes,
                "custom": custom_changes,
            }
            for side, changes in (("reference", reference_changes), ("custom", custom_changes)):
                for group, counts in changes.items():
                    cache_counts["recurrent_state_tensors"] += counts["tensors"]
                    cache_counts["recurrent_state_tensors_changed"] += counts["changed"]
                if changes["conv"]["tensors"] + changes["ssm"]["tensors"] and not (
                    changes["conv"]["changed"] + changes["ssm"]["changed"]
                ):
                    errors.append(f"{side} convolution and recurrent states did not change during decode")

            if not bool(torch.equal(prompt, prompt_original)):
                errors.append("prompt token IDs changed during batch execution")
            if not bool(torch.equal(continuation, continuation_original)):
                errors.append("continuation token IDs changed during batch execution")

        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            cache_report["traceback"] = traceback.format_exc()

        batch_metrics = _summarize_logit_records(batch_records)
        all_records.extend(batch_records)
        cache_report["errors"] = errors
        cache_report["passed"] = not errors
        result = {
            "batch_index": batch_index,
            "batch_size": batch_size,
            "prompt_length": prompt_length,
            "continuation_length": continuation_length,
            "positions_expected": batch_size * continuation_length,
            "positions_compared": batch_metrics["positions"],
            "metrics": batch_metrics,
            "positions": positions,
            "cache_validation": cache_report,
            "passed": bool(batch_metrics["passed"] and cache_report["passed"]),
        }
        if "traceback" in cache_report:
            result["traceback"] = cache_report["traceback"]
        batch_results.append(result)
        cache_errors.extend(
            {"batch_index": batch_index, "error": error}
            for error in errors
        )

    overall_metrics = _summarize_logit_records(all_records)
    all_batches_completed = len(batch_results) == len(test_set) and all(
        result["positions_compared"] == result["positions_expected"] for result in batch_results
    )
    cache_passed = len(batch_results) == len(test_set) and all(
        result["cache_validation"]["passed"] for result in batch_results
    )
    overall_metrics["passed"] = bool(all_batches_completed and overall_metrics["passed"])
    return {
        "status": "PASS" if overall_metrics["passed"] and cache_passed else "FAIL",
        "evaluator_correctness_passed": overall_metrics["passed"],
        "batch_pass_policy": (
            "Per-batch diagnostic uses the official thresholds; overall evaluator correctness uses "
            "the official thresholds aggregated across all positions."
        ),
        "batches_expected": len(test_set),
        "batches_tested": len(batch_results),
        "batches_passed": sum(result["passed"] for result in batch_results),
        "batches_failed": sum(not result["passed"] for result in batch_results),
        "all_batches_completed": all_batches_completed,
        "metrics": overall_metrics,
        "cache_validation": {
            "status": "PASS" if cache_passed else "FAIL",
            **cache_counts,
            "errors": cache_errors,
        },
        "batches": batch_results,
    }


def build_pending_report(environment, expected_batches, reason=None):
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PENDING",
        "gpu_execution_status": "PENDING",
        "environment": environment,
        "batches_expected": expected_batches,
        "batches_tested": 0,
        "batches_passed": 0,
        "batches_failed": 0,
        "metrics": {
            "positions": 0,
            "top1_agreement": None,
            "top1_strict": None,
            "mean_kl": None,
            "max_kl": None,
            "finite": None,
            "max_abs_error": None,
            "max_relative_error": None,
            "passed": None,
        },
        "cache_validation": {
            "status": "PENDING",
            "batches_checked": 0,
            "prefill_cache_sets_checked": 0,
            "cache_resets_checked": 0,
            "decode_steps_checked": 0,
            "recurrent_state_tensors": 0,
            "recurrent_state_tensors_changed": 0,
            "errors": [],
        },
        "batches": [],
        "blockers": readiness_blockers(environment),
        "reason": reason or "A ready CUDA/Triton environment and complete model weights are required.",
    }


def run_gpu_validation(submission_dir, test_set_path=None):
    import torch

    from gdnbench import baseline_slots, load_dims, model_path
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import load_test_set
    from gdnbench.slots import load_submission
    from gdnbench.weights import load_weights

    model_dir = model_path()
    dims = load_dims(model_dir)
    weights = load_weights(model_dir)
    submission = load_submission(submission_dir)
    reference = SlotBackbone(weights, dims, baseline_slots())
    custom_weights = {name: tensor.clone() for name, tensor in weights.items()}
    if submission.backbone is not None:
        custom = submission.backbone(custom_weights, dims)
        custom_backbone_type = "submission.Backbone"
    else:
        custom = SlotBackbone(custom_weights, dims, submission.slots)
        custom_backbone_type = "SlotBackbone with submission kernels"

    test_set = load_test_set(test_set_path)
    results = run_backbone_pair(
        reference, custom, test_set, dims, dims.vocab, weights["embed_tokens.weight"].dtype
    )
    report = {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "gpu_execution_status": "COMPLETED",
        "gpu": torch.cuda.get_device_name(torch.cuda.current_device()),
        "reference_backbone": "gdnbench.backbone.SlotBackbone with baseline_slots",
        "custom_backbone": custom_backbone_type,
        "weights": "Loaded once; custom backbone receives byte-identical tensor clones.",
        "thresholds": {
            "top1_agreement_min": E2E_TOP1_MIN,
            "mean_kl_max": E2E_KL_MAX,
            "comparison": "gdnbench.e2e_bench._compare (tie-aware top-1 and KL(base || custom))",
        },
        **results,
    }
    del custom, reference, custom_weights, weights
    torch.cuda.empty_cache()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default=os.path.join(ROOT, "my_submission"))
    parser.add_argument("--test-set", default=DEV_TEST_SET, help="evaluator-format JSON test set")
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    args = parser.parse_args(argv)

    environment = collect_environment(ROOT)
    write_json_report(ENVIRONMENT_REPORT, environment)
    try:
        expected = expected_batch_count(args.test_set)
    except Exception as exc:
        report = build_pending_report(environment, 0, "The requested E2E test set could not be loaded.")
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        write_json_report(args.out, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"Backbone E2E report saved to {os.path.abspath(args.out)}")
        return 1
    blockers = readiness_blockers(environment)
    if blockers:
        report = build_pending_report(
            environment,
            expected,
            "E2E execution requires CUDA, Triton, and the complete model weights.",
        )
        write_json_report(args.out, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"Backbone E2E report saved to {os.path.abspath(args.out)}")
        return 2

    try:
        report = run_gpu_validation(args.submission, args.test_set)
        report["environment"] = environment
    except Exception as exc:
        report = build_pending_report(environment, expected)
        report["status"] = "ERROR"
        report["gpu_execution_status"] = "FAILED_TO_START"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Backbone E2E report saved to {os.path.abspath(args.out)}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
