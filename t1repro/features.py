"""Load derived features, apply frozen LR models, and build decision windows."""
from __future__ import annotations

import json
import warnings
from functools import lru_cache

import numpy as np

from .ccd import detrend_z
from .constants import CCD_DIR, FEATURE_NAMES, MODEL_DIR, REAL_DIR


def model_path(tag):
    return MODEL_DIR / f"lr_{tag}.json"


def load_model(tag):
    with open(model_path(tag), "r", encoding="utf-8") as f:
        model = json.load(f)
    if tuple(model["feature_names"]) != FEATURE_NAMES:
        raise ValueError(f"Feature order mismatch in {model_path(tag)}")
    coef = np.asarray(model["coef"], dtype=np.float64)
    if coef.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} LR coefficients, got {coef.shape}")
    return model


def flat(x):
    """28 features: 14 within-window means followed by 14 standard deviations."""
    return np.concatenate([x.mean(2), x.std(2)], axis=1)


def sigmoid(x):
    """Stable NumPy-only sigmoid, equivalent to sklearn's positive-class expit."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def lr_predict(windows, model):
    features = flat(windows.transpose(0, 2, 1))
    linear = features @ np.asarray(model["coef"], float) + float(model["intercept"])
    if not np.all(np.isfinite(linear)):
        raise ValueError("Non-finite LR logit; check the input feature cache")
    return sigmoid(linear)


def windows(x, t, win, stride):
    """Non-overlapping-stride indexing; timestamps are window centres."""
    idx = np.arange(0, len(t) - win + 1, stride)
    return x[idx[:, None] + np.arange(win)[None, :]], t[idx + win // 2]


@lru_cache(maxsize=None)
def ccd_z(scene):
    """Main-table CCD: direct 60 s detrending, with no native-CCD gates."""
    path = CCD_DIR / f"{scene}.npz"
    with np.load(path, allow_pickle=False) as d:
        prns = [int(p) for p in d["prns"]]
        t = d[f"P{prns[0]}_t"]
        zs = [np.abs(detrend_z(t, d[f"P{p}_code_m"] - d[f"P{p}_car_m"])) for p in prns]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return t, np.nanmax(np.vstack(zs), axis=0)


def stat_ccd(t5, score, tw, half):
    """Max CCD z in the centre-aligned subwindow [c-half, c+half]."""
    out = np.full(tw.size, np.nan)
    for i, centre in enumerate(tw):
        m = (t5 >= centre - half) & (t5 <= centre + half)
        if m.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[i] = np.nanmax(score[m])
    return out


def build_window_scores(win, stride, tag):
    """Build all five judge scores on exactly the same real-data windows."""
    model = load_model(tag)
    if int(model["window_frames"]) != win or int(model["stride_frames"]) != stride:
        raise ValueError(f"Model {tag} does not match win={win}, stride={stride}")
    per = {}
    half = win / 100.0 * 0.5
    for path in sorted(REAL_DIR.glob("*.npz")):
        name = path.stem
        with np.load(path, allow_pickle=False) as d:
            x, t = d["X"], d["t"]
        w, tw = windows(x, t, win, stride)
        t5, score = ccd_z(name)
        per[name] = {
            "tw": tw,
            "pwr": w[:, :, [6, 13]].mean(axis=(1, 2)),
            "logp": w[:, :, [0, 7]].mean(axis=(1, 2)),
            "shape": w[:, :, [1, 2, 8, 9]].mean(axis=(1, 2)),
            "ccd": stat_ccd(t5, score, tw, half),
            "lr": lr_predict(w, model),
        }
    return per
