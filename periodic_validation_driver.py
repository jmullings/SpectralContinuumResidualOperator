#!/usr/bin/env python3
"""Periodic validation & baseline-diffing driver for SCRO.

Examples:
    # Run full --self-test, emit cert.json + requirements_coverage.json, diff vs baseline
    python3 periodic_validation_driver.py

    # Snapshot current green run as the new baseline
    python3 periodic_validation_driver.py --update-baseline

    # Fail if libscro.dylib or scro_harness.py hashes drifted from baseline
    python3 periodic_validation_driver.py --strict-artifacts
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="SCRO periodic self-test and baseline diff driver."
    )
    parser.add_argument("--cert", default=os.path.join(_ROOT, "cert.json"))
    parser.add_argument(
        "--requirements", default=os.path.join(_ROOT, "requirements_coverage.json")
    )
    parser.add_argument(
        "--baseline", default=os.path.join(_ROOT, "baselines", "cert_baseline.json")
    )
    parser.add_argument("--strict-artifacts", action="store_true")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()

    cmd = [
        sys.executable,
        os.path.join(_ROOT, "scro_harness.py"),
        "--self-test",
        "--out",
        args.cert,
        "--emit-requirements",
        args.requirements,
    ]
    if not args.update_baseline and os.path.exists(args.baseline):
        cmd.extend(["--baseline", args.baseline])
    if args.strict_artifacts:
        cmd.append("--strict-artifacts")

    proc = subprocess.run(cmd, cwd=_ROOT)
    if proc.returncode != 0:
        return proc.returncode

    if args.update_baseline:
        baseline_dir = os.path.dirname(os.path.abspath(args.baseline))
        os.makedirs(baseline_dir, exist_ok=True)
        shutil.copy2(args.cert, args.baseline)
        req_base = os.path.join(baseline_dir, "requirements_baseline.json")
        if os.path.exists(args.requirements):
            shutil.copy2(args.requirements, req_base)
        print(f"[periodic-driver] Baseline updated: {args.baseline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
