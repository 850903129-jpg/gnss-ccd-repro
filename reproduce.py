#!/usr/bin/env python3
"""Reproduce the T1 main tables from derived feature caches.

The caches are not redistributed with this repository; obtain them and pass
``--data-dir`` (or set ``T1REPRO_DATA``).
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_DIR = ROOT / "expected"


def assert_close(actual, expected, path="root", rtol=1e-9, atol=1e-9):
    """Recursively compare JSON-like results, including None-valued missed alarms."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise AssertionError(f"{path}: key mismatch")
        for key in expected:
            assert_close(actual[key], expected[key], f"{path}.{key}", rtol, atol)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AssertionError(f"{path}: list mismatch")
        for i, value in enumerate(expected):
            assert_close(actual[i], value, f"{path}[{i}]", rtol, atol)
        return
    if expected is None or actual is None:
        if actual is not expected:
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
        return
    if isinstance(expected, numbers.Real) and not isinstance(expected, bool):
        if not isinstance(actual, numbers.Real) or not math.isclose(
                float(actual), float(expected), rel_tol=rtol, abs_tol=atol):
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
        return
    if actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")


def check_against_expected(output_dir):
    for name in ("recalib_5pct.json", "fair_compare.json", "summary.json"):
        with open(EXPECTED_DIR / name, "r", encoding="utf-8") as f:
            expected = json.load(f)
        with open(Path(output_dir) / name, "r", encoding="utf-8") as f:
            actual = json.load(f)
        assert_close(actual, expected, name)
        print(f"[check] {name}: OK")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results",
                        help="Where to write generated tables (default: results/)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Directory holding real/, ccd_track/, and train/")
    parser.add_argument("--no-check", action="store_true",
                        help="Skip comparison with the frozen expected outputs")
    args = parser.parse_args(argv)

    if args.data_dir:
        os.environ["T1REPRO_DATA"] = str(args.data_dir.expanduser().resolve())

    from t1repro.constants import WINDOW_CONFIGS
    from t1repro.dataset import require_data
    from t1repro.evaluate import ccd_native, nominal_compare, window_loo
    from t1repro.features import build_window_scores
    from t1repro.report import write_results

    data_dir = require_data()
    print(f"[data] {data_dir}")

    recalib = {}
    per_5s = None
    for win, stride, label, tag in WINDOW_CONFIGS:
        print(f"[build] {label}")
        per = build_window_scores(win, stride, tag)
        if win == 250:
            per_5s = per
        recalib[label] = window_loo(per, label)
    print("[build] CCD native path")
    recalib["CCD专项"] = ccd_native()
    print("[build] nominal-5% comparison")
    fair = nominal_compare(per_5s)
    summary = write_results(args.output_dir, recalib, fair)

    if not args.no_check:
        check_against_expected(args.output_dir)

    deploy = summary["deploy_5s"]
    nominal = summary["nominal_5pct"]
    print("\nT1 reproduction completed")
    print(f"  deploy OR3: {deploy['or3_reported']}/{deploy['or3_total']} scenes; "
          f"worst = {deploy['or3_worst_delay_s']:.3f} s (window centre)")
    print(f"  online-available equivalent = {deploy['or3_online_available_delay_s']:.3f} s")
    print(f"  per-scene delays = {deploy['or3_delays_s']}")
    print(f"  fold-specific ds8 delays = {deploy['or3_fold_ds8_delay_s']}")
    print(f"  nominal-5% OR3 worst = {nominal['or3_worst_delay_s']:.3f} s; "
          f"static-control FAR = {100 * nominal['or3_static_control_far']:.2f}%")
    print(f"  outputs: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())