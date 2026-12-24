#!/usr/bin/env python3
"""Readiness-gated benchmark runner for the extra E2E scenarios requested beyond settings.py.

Official evaluator scenarios remain untouched in gdnbench/settings.py:
  prefill_b1_t4096, prefill_b8_t512, decode_b1_ctx512, decode_b32_ctx256

This supplemental script covers the three additional L4 scenarios requested in the project plan:
  prefill_b8_t4096, decode_b1_ctx4096, decode_b64_ctx1024
"""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.l4_pipeline import (
    REPORT_DIR,
    collect_environment,
    readiness_blockers,
    timestamp_utc,
    write_json_report,
)


EXTRA_E2E_SCENARIOS = [
    dict(name="prefill_b8_t4096", kind="prefill", batch=8, prompt=4096),
    dict(name="decode_b1_ctx4096", kind="decode", batch=1, prompt=4096, steps=32),
    dict(name="decode_b64_ctx1024", kind="decode", batch=64, prompt=1024, steps=32),
]
DEFAULT_REPORT = os.path.join(REPORT_DIR, "extra_e2e_benchmark.json")


def build_pending_extra_report(environment, reason=None):
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PENDING",
        "environment_status": environment.get("status"),
        "gpu": environment.get("gpu"),
        "scenarios": [sc["name"] for sc in EXTRA_E2E_SCENARIOS],
        "results": [],
        "blockers": readiness_blockers(environment),
        "note": "Supplemental scenarios outside gdnbench/settings.py; official 4-scenario score is unchanged.",
        "reason": reason or "Authorized NVIDIA L4 environment with CUDA/Triton and weights is required.",
    }


def run_extra_scenarios(submission_dir, quick=False):
    import statistics

    import torch

    from gdnbench import baseline_slots, load_dims, load_submission, model_path
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _free, _paired_decode, _scenario_peak_memory, _scenario_work_items, run_scenario
    from gdnbench.settings import E2E_ROUNDS
    from gdnbench.weights import load_weights

    path = model_path()
    dims = load_dims(path)
    weights = load_weights(path)
    sub = load_submission(submission_dir)
    base = SlotBackbone(weights, dims, baseline_slots())
    mine = (
        sub.backbone({k: v.clone() for k, v in weights.items()}, dims)
        if sub.backbone is not None
        else SlotBackbone(weights, dims, sub.slots)
    )
    rounds = 3 if quick else E2E_ROUNDS
    results = []
    for sc in EXTRA_E2E_SCENARIOS:
        for bb in (base, mine):
            run_scenario(bb, sc, seed=1000)
            _free(bb)
        peak_memory = {
            "baseline": _scenario_peak_memory(base, sc),
            "submission": _scenario_peak_memory(mine, sc),
        }
        if sc["kind"] == "decode":
            tb, ts, sp = _paired_decode(base, mine, sc, max(2, rounds // 3))
        else:
            times = {"baseline": [], "submission": []}
            ratios = []
            for r in range(rounds):
                order = ("baseline", "submission") if r % 2 == 0 else ("submission", "baseline")
                for name in order:
                    bb = base if name == "baseline" else mine
                    times[name].append(run_scenario(bb, sc, seed=r))
                    _free(bb)
                ratios.append(times["baseline"][-1] / times["submission"][-1])
            tb = statistics.median(times["baseline"])
            ts = statistics.median(times["submission"])
            sp = statistics.median(ratios)
        work_items = _scenario_work_items(sc)
        results.append({
            "scenario": sc["name"],
            "baseline_ms": round(tb, 3),
            "submission_ms": round(ts, 3),
            "speedup": round(sp, 4),
            "unit": "ms per decode step" if sc["kind"] == "decode" else "ms per prefill",
            "throughput": {
                "unit": "tokens/second",
                "baseline": work_items / (tb / 1000.0),
                "submission": work_items / (ts / 1000.0),
            },
            "peak_memory": peak_memory,
        })
    del mine, base, weights
    torch.cuda.empty_cache()
    return {
        "schema_version": 1,
        "generated_at_utc": timestamp_utc(),
        "status": "PASS",
        "gpu": torch.cuda.get_device_name(0),
        "scenarios": [sc["name"] for sc in EXTRA_E2E_SCENARIOS],
        "results": results,
        "note": "Supplemental scenarios outside gdnbench/settings.py; official 4-scenario score is unchanged.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default=os.path.join(ROOT, "my_submission"))
    parser.add_argument("--out", default=DEFAULT_REPORT)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    environment = collect_environment(ROOT)
    blockers = readiness_blockers(environment)
    if blockers:
        report = build_pending_extra_report(environment)
        write_json_report(args.out, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"Extra E2E benchmark report saved to {os.path.abspath(args.out)}")
        return 2

    try:
        report = run_extra_scenarios(args.submission, quick=args.quick)
    except Exception as exc:
        report = build_pending_extra_report(environment, "Extra E2E benchmark failed during execution.")
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Extra E2E benchmark report saved to {os.path.abspath(args.out)}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
