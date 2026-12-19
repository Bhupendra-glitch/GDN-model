#!/usr/bin/env python3
"""Benchmark all five kernels using the evaluator's CUDA-event interleaving methodology."""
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
    ROOT,
    build_pending_benchmark_report,
    collect_environment,
    readiness_blockers,
    run_official_benchmark,
    write_json_report,
)


DEFAULT_REPORT = os.path.join(REPORT_DIR, "l4_kernel_benchmark.json")
ENVIRONMENT_REPORT = os.path.join(REPORT_DIR, "l4_environment.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default=os.path.join(ROOT, "my_submission"))
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    parser.add_argument("--quick", action="store_true", help="use the evaluator's shorter timing duration")
    args = parser.parse_args(argv)

    environment = collect_environment(ROOT)
    write_json_report(ENVIRONMENT_REPORT, environment)
    blockers = readiness_blockers(environment)
    if blockers:
        report = build_pending_benchmark_report(
            environment,
            "Benchmarking has not started because preflight requirements are not met.",
        )
        write_json_report(args.out, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        print(f"Kernel benchmark report saved to {os.path.abspath(args.out)}")
        return 2

    try:
        report = run_official_benchmark(ROOT, args.submission, quick=args.quick)
    except Exception as exc:
        report = build_pending_benchmark_report(
            environment,
            "Benchmark setup failed before a complete measurement run.",
        )
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    report["environment_status"] = environment["status"]
    write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Kernel benchmark report saved to {os.path.abspath(args.out)}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
