#!/usr/bin/env python3
"""Correctness-gated, deterministic launch-configuration sweep for the five submission kernels."""
import argparse
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.kernel_tuning import build_pending_report, load_benchmark_context, run_autotune
from scripts.l4_pipeline import REPORT_DIR, timestamp_utc, write_json_report, collect_environment


DEFAULT_REPORT = os.path.join(REPORT_DIR, "kernel_autotune.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    parser.add_argument("--submission", default=os.path.join(ROOT, "my_submission"))
    parser.add_argument("--quick", action="store_true", help="Use the evaluator's shorter quick timing schedule")
    args = parser.parse_args(argv)

    environment = collect_environment(ROOT)
    if environment["status"] != "READY":
        report = build_pending_report(
            environment,
            "Fixed launch candidates are checked against official tolerances before any candidate is timed.",
        )
        report["tool"] = "autotune_kernels"
        report["quick"] = args.quick
        path = write_json_report(args.out, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"Auto-tune report saved to {path}")
        return 0

    try:
        context = load_benchmark_context(ROOT, args.submission)
        report = run_autotune(context, quick=args.quick)
        report["environment"] = environment
        report["quick"] = args.quick
    except Exception as exc:
        report = {
            "schema_version": 1,
            "generated_at_utc": timestamp_utc(),
            "status": "ERROR",
            "environment": environment,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        path = write_json_report(args.out, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"Auto-tune report saved to {path}")
        return 1

    path = write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Auto-tune report saved to {path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
