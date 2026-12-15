#!/usr/bin/env python3
"""Refit or audit the two frozen logistic-regression models.

The main reproduction does not need scikit-learn. This optional script uses the
11 power-matched synthetic training caches (obtained separately, see DATA.md) to
audit model provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_windows(win, stride):
    from t1repro.constants import TRAIN_DIR

    xs, ys = [], []
    files = sorted(TRAIN_DIR.glob("*_pm.npz"))
    if len(files) != 11:
        raise RuntimeError(f"Expected 11 power-matched training caches, found {len(files)}")
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            x, y = d["X"], d["y"]
        for i in range(0, len(y) - win + 1, stride):
            xs.append(x[i:i + win].T)
            ys.append(int(y[i:i + win].mean() > 0.5))
    return (np.asarray(xs, dtype=np.float32), np.asarray(ys),
            [{"file": p.name, "sha256": sha256(p)} for p in files])


def fit_model(win, stride, tag):
    from sklearn.linear_model import LogisticRegression
    import sklearn

    from t1repro.constants import FEATURE_NAMES
    from t1repro.features import flat

    x, y, files = training_windows(win, stride)
    features = flat(x)
    if features.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError("Unexpected LR feature dimension")
    estimator = LogisticRegression(max_iter=3000, C=0.5).fit(features, y)
    return {
        "schema_version": 1,
        "model": "binary LogisticRegression; positive-class probability = sigmoid(X @ coef + intercept)",
        "window_frames": win,
        "stride_frames": stride,
        "window_seconds": win / 50.0,
        "stride_seconds": stride / 50.0,
        "frame_rate_hz": 50,
        "C": 0.5,
        "max_iter": 3000,
        "solver": estimator.solver,
        "n_training_windows": int(len(y)),
        "n_positive_windows": int(y.sum()),
        "n_features": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "coef": estimator.coef_.ravel().tolist(),
        "intercept": float(estimator.intercept_[0]),
        "training_files": files,
        "training_scope": "power-matched synthetic injections on cleanStatic/ds1-ds4; ds7/ds8 excluded",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }


def check_model(fitted, frozen):
    differences = {
        "max_abs_coef": float(np.max(np.abs(
            np.asarray(fitted["coef"]) - np.asarray(frozen["coef"])))),
        "abs_intercept": abs(fitted["intercept"] - frozen["intercept"]),
    }
    for key in ("window_frames", "stride_frames", "n_training_windows",
                "n_positive_windows", "feature_names", "training_files"):
        if fitted[key] != frozen[key]:
            raise AssertionError(f"Model provenance mismatch: {key}")
    if not np.allclose(fitted["coef"], frozen["coef"], rtol=1e-6, atol=1e-7):
        raise AssertionError(f"LR coefficients differ: {differences}")
    if not np.isclose(fitted["intercept"], frozen["intercept"], rtol=1e-6, atol=1e-7):
        raise AssertionError(f"LR intercept differs: {differences}")
    return differences


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--export", action="store_true", help="Overwrite the frozen JSON models after refitting")
    action.add_argument("--check", action="store_true", help="Refit and compare without writing (default)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Directory holding real/, ccd_track/, and train/")
    args = parser.parse_args(argv)

    if args.data_dir:
        os.environ["T1REPRO_DATA"] = str(args.data_dir.expanduser().resolve())

    from t1repro.constants import MODEL_DIR, WINDOW_CONFIGS
    from t1repro.dataset import require_data
    from t1repro.features import load_model

    require_data()
    for win, stride, _label, tag in WINDOW_CONFIGS:
        print(f"[fit] {tag}: win={win}, stride={stride}")
        fitted = fit_model(win, stride, tag)
        path = MODEL_DIR / f"lr_{tag}.json"
        if args.export:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(fitted, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write("\n")
            print(f"[write] {path}")
        else:
            frozen = load_model(tag)
            differences = check_model(fitted, frozen)
            print(f"[check] {tag}: OK; {differences}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
