#!/usr/bin/env python3
"""Check whether this process has the dependencies, CUDA GPU, and weights for L4 validation."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.l4_pipeline import REPORT_DIR, ROOT, collect_environment, write_json_report


DEFAULT_REPORT = os.path.join(REPORT_DIR, "l4_environment.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_REPORT, help="JSON report path")
    args = parser.parse_args(argv)
    report = collect_environment(ROOT)
    path = write_json_report(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Environment report saved to {path}")
    return 0 if report["status"] == "READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
