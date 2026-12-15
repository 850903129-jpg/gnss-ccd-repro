"""Threshold calibration, first-alarm logic, and the two T1 comparisons."""
from __future__ import annotations

import warnings

import numpy as np

from .ccd import load_scen, native_max_abs_z
from .constants import (
    CCD_DIR, CLEAN, DYNAMIC_CONTROL, JUDGES, METHODS, NOMINAL_CALIB,
    ONSET, RECS, SCENES, TWO_SIDED,
)


def mask(tw, lo=CLEAN[0], hi=CLEAN[1]):
    tw = np.asarray(tw, float)
    return (tw >= lo) & (tw < hi)


def values(tw, score, lo=CLEAN[0], hi=CLEAN[1], decim=1):
    score = np.asarray(score, float)
    selected = mask(tw, lo, hi) & np.isfinite(score)
    return score[selected][::decim]


def far_of(tw, score, threshold, lo=CLEAN[0], hi=CLEAN[1], decim=1):
    selected = values(tw, score, lo, hi, decim)
    return float(np.mean(selected > threshold)) if selected.size else float("nan")


def first_delay(tw, score, threshold, onset, persist=2):
    """First of ``persist`` consecutive above-threshold windows after onset."""
    score = np.asarray(score, float)
    for i in np.where(tw >= onset)[0]:
        if i + persist <= score.size and np.all(score[i:i + persist] > threshold):
            return float(tw[i] - onset)
    return None


def _nmax(stack):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(np.vstack(stack), axis=0)


def scores_for_fold(per, calib, judges=JUDGES):
    """Fit two-sided centres and per-judge 95th percentiles on calibration only."""
    med = {}
    dev = {}
    for judge in TWO_SIDED:
        pool = np.concatenate([values(per[n]["tw"], per[n][judge]) for n in calib])
        med[judge] = float(np.nanmedian(pool))
        dev[judge] = {n: np.abs(np.asarray(per[n][judge], float) - med[judge]) for n in per}
    for judge in ("ccd", "lr"):
        dev[judge] = {n: np.asarray(per[n][judge], float) for n in per}

    thresholds = {}
    for judge in judges:
        pool = np.concatenate([values(per[n]["tw"], dev[judge][n]) for n in calib])
        thresholds[judge] = float(np.nanquantile(pool, 0.95))
    normalized = {n: {j: dev[j][n] / thresholds[j] for j in judges} for n in per}
    return normalized, thresholds, med


def window_loo(per, label):
    """Five-fold recording-level recalibration plus the five-segment deploy point."""
    folds = {}
    for held in RECS:
        calib = [n for n in RECS if n != held]
        normalized, thresholds, med = scores_for_fold(per, calib)
        folds[held] = {
            "calib": calib, "thr": thresholds, "med": med, "far": {}, "u_thr": {},
            "delay": {}, "n_calib": int(sum(int(np.sum(mask(per[n]["tw"]))) for n in calib)),
        }
        for name, judges in METHODS.items():
            score = {n: _nmax([normalized[n][j] for j in judges]) for n in per}
            pool = np.concatenate([values(per[n]["tw"], score[n]) for n in calib])
            u_threshold = float(np.nanquantile(pool, 0.95))
            folds[held]["u_thr"][name] = u_threshold
            folds[held]["far"][name] = far_of(per[held]["tw"], score[held], u_threshold)
            folds[held].setdefault("far_indep", {})[name] = far_of(
                per[held]["tw"], score[held], u_threshold, decim=5)
            if held in SCENES:
                folds[held]["delay"][name] = first_delay(
                    per[held]["tw"], score[held], u_threshold, ONSET[held])
        for scene in ("ds7", "ds8"):
            for name, judges in METHODS.items():
                score = _nmax([normalized[scene][j] for j in judges])
                folds[held].setdefault("ds78", {}).setdefault(name, {})[scene] = first_delay(
                    per[scene]["tw"], score, folds[held]["u_thr"][name], ONSET[scene])

    normalized, thresholds, med = scores_for_fold(per, list(RECS))
    deploy = {
        "thr": thresholds, "med": med, "u_thr": {}, "delay": {}, "far": {},
        "far_indep": {}, "n_calib": int(sum(int(np.sum(mask(per[n]["tw"]))) for n in RECS)),
    }
    for name, judges in METHODS.items():
        score = {n: _nmax([normalized[n][j] for j in judges]) for n in per}
        pool = np.concatenate([values(per[n]["tw"], score[n]) for n in RECS])
        deploy["u_thr"][name] = float(np.nanquantile(pool, 0.95))
        for n in RECS:
            deploy["far"].setdefault(name, {})[n] = far_of(
                per[n]["tw"], score[n], deploy["u_thr"][name])
            deploy["far_indep"].setdefault(name, {})[n] = far_of(
                per[n]["tw"], score[n], deploy["u_thr"][name], decim=5)
        for scene in SCENES:
            deploy["delay"].setdefault(name, {})[scene] = first_delay(
                per[scene]["tw"], score[scene], deploy["u_thr"][name], ONSET[scene])
        deploy["far"].setdefault("cleanStatic_late", {})[name] = far_of(
            per["cleanStatic"]["tw"], score["cleanStatic"], deploy["u_thr"][name], 95.0, 250.0)
    return {"folds": folds, "deploy": deploy, "label": label}


def ccd_native():
    """Native 5 Hz CCD path: repair + gates, five consecutive samples, LOO thresholds."""
    recs = {}
    for scene in RECS + ("ds7", "ds8"):
        data = load_scen(CCD_DIR / f"{scene}.npz")
        if data is None:
            raise FileNotFoundError(f"Missing native CCD cache: {scene}.npz")
        recs[scene] = native_max_abs_z(data)

    def native_far(ts, score, threshold, lo=CLEAN[0], hi=CLEAN[1], decim=1):
        selected = (ts >= lo) & (ts < hi) & np.isfinite(score)
        sample = score[selected][::decim]
        return float(np.mean(sample > threshold)) if sample.size else float("nan")

    def native_delay(ts, score, threshold, onset, persist=5):
        for i in np.where(ts >= onset)[0]:
            segment = score[i:i + persist]
            if segment.size == persist and np.all(segment > threshold):
                return float(ts[i] - onset)
        return None

    out = {"folds": {}, "deploy": {}, "old_thr": 2.79}
    for held in RECS:
        calib = [n for n in RECS if n != held]
        pool = np.concatenate([
            recs[n][1][(recs[n][0] >= CLEAN[0]) & (recs[n][0] < CLEAN[1])
                       & np.isfinite(recs[n][1])] for n in calib])
        threshold = float(np.nanquantile(pool, 0.95))
        out["folds"][held] = {
            "thr": threshold,
            "far": native_far(*recs[held], threshold),
            "far_indep": native_far(*recs[held], threshold, decim=5),
            "old_far": native_far(*recs[held], out["old_thr"]),
            "n_calib": int(pool.size),
            "ds7": native_delay(*recs["ds7"], threshold, ONSET["ds7"]),
            "ds8": native_delay(*recs["ds8"], threshold, ONSET["ds8"]),
        }
    pool = np.concatenate([
        recs[n][1][(recs[n][0] >= CLEAN[0]) & (recs[n][0] < CLEAN[1])
                   & np.isfinite(recs[n][1])] for n in RECS])
    threshold = float(np.nanquantile(pool, 0.95))
    out["deploy"] = {
        "thr": threshold, "n_calib": int(pool.size),
        "far": {n: native_far(*recs[n], threshold) for n in RECS},
        "far_indep": {n: native_far(*recs[n], threshold, decim=5) for n in RECS},
        "old_far": {n: native_far(*recs[n], out["old_thr"]) for n in RECS},
        "delay": {k: native_delay(*recs[k], threshold, ONSET[k]) for k in SCENES},
        "old_delay": {k: native_delay(*recs[k], out["old_thr"], ONSET[k]) for k in SCENES},
        "valid_frac": {},
    }
    for scene in ("ds7", "ds8"):
        data = load_scen(CCD_DIR / f"{scene}.npz")
        out["deploy"]["valid_frac"][scene] = float(np.mean(
            [np.mean(v["valid"]) for v in data.values()]))
    return out


def nominal_compare(per):
    """Nominal-5% comparison: calibration on cleanStatic [80,250) only.

    The resulting static-control FAR is measured on ds1--ds4 [20,90), and the
    dynamic FAR on cleanDynamic [20,240). These are deliberately separate from
    the five-segment deploy/LOO comparison above.
    """
    base = per["cleanStatic"]
    selected = (base["tw"] >= NOMINAL_CALIB[0]) & (base["tw"] < NOMINAL_CALIB[1])
    med = {
        j: float(np.nanmedian(np.asarray(base[j], float)[selected]))
        for j in ("pwr", "logp", "shape")
    }
    for name in per:
        for judge, centre in med.items():
            per[name][judge] = np.abs(np.asarray(per[name][judge], float) - centre)
    thresholds = {
        j: float(np.nanquantile(np.asarray(base[j], float)[selected], 0.95)) for j in JUDGES
    }
    normalized = {
        n: {j: np.asarray(per[n][j], float) / thresholds[j] for j in JUDGES} for n in per
    }
    methods = {
        "能量(C/N0)": ("pwr",),
        "电平(log|P|)": ("logp",),
        "形状(E/L)": ("shape",),
        "CCD(z)": ("ccd",),
        "LR": ("lr",),
        "OR_CCD+LR": ("ccd", "lr"),
        "OR_能量+形状+CCD": ("pwr", "shape", "ccd"),
    }
    rows = {}
    for name, judges in methods.items():
        score = {n: _nmax([normalized[n][j] for j in judges]) for n in per}
        u_threshold = float(np.nanquantile(score["cleanStatic"][selected], 0.95))
        first = {
            scene: first_delay(per[scene]["tw"], score[scene], u_threshold, ONSET[scene])
            for scene in SCENES
        }
        far_static = float(np.nanmean([
            far_of(per[k]["tw"], score[k], u_threshold, 20.0, 90.0)
            for k in ("ds1", "ds2", "ds3", "ds4")
        ]))
        far_dynamic = far_of(
            per["cleanDynamic"]["tw"], score["cleanDynamic"], u_threshold, *DYNAMIC_CONTROL)
        rows[name] = {
            "u_thr": u_threshold, "first": first,
            "far_static_ctrl": far_static, "far_dynamic": far_dynamic,
        }
    return rows
