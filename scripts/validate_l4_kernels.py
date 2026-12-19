#!/usr/bin/env python3
"""Validate all five submission kernels against the official evaluator references."""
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
    build_validation_report,
    collect_environment,
    readiness_blockers,
    run_official_validation,
    write_json_report,
)


DEFAULT_REPORT = os.path.join(REPORT_DIR, "l4_kernel_validation.json")
ENVIRONMENT_REPORT = os.path.join(REPORT_DIR, "l4_environment.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", default=os.path.join(ROOT, "my_submission"))
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    args = parser.parse_args(argv)

    environment = collect_environment(ROOT)
    write_json_report(ENVIRONMENT_REPORT, environment)
    blockers = readiness_blockers(environment)
    if blockers:
        report = build_validation_report({}, environment, status="PENDING")
        report["blockers"] = blockers
        report["reason"] = "Validation requires a ready CUDA/Triton environment and available model weights."
        print(json.dumps(report, indent=2, sort_keys=True))
        write_json_report(args.out, report)
        print(f"Kernel validation report saved to {os.path.abspath(args.out)}")
        return 2

    try:
        results = run_official_validation(ROOT, args.submission)
        report = build_validation_report(results, environment)
    except Exception as exc:
        report = build_validation_report(
            {},
            environment,
            status="ERROR",
            error=f"{type(exc).__name__}: {exc}",
        )
        report["traceback"] = traceback.format_exc()

    write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Kernel validation report saved to {os.path.abspath(args.out)}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
