"""CCD transformations used by the main-window and native-CCD experiments.

The main-window CCD uses ``detrend_z`` directly, without Hampel repair or the
three quality gates. The native CCD experiment calls ``load_scen`` and ``zmat``
with the frozen repair/gate settings below. Keeping the two paths separate is
intentional: their thresholds and detection delays are not interchangeable.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

W_S = 60.0
MIN_N = 30
REPAIR = True
MED = 0
HARD_GATES = True


def detrend_z(t, x, w=W_S, min_n=MIN_N):
    """Causal 60 s robust linear detrending followed by MAD normalization."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    z = np.full(x.shape, np.nan)
    for i in range(x.size):
        lo = np.searchsorted(t, t[i] - w, side="left")
        seg, tt = x[lo:i], t[lo:i]
        if seg.size < min_n:
            continue
        m = np.ones(seg.size, bool)
        p = None
        for _ in range(2):
            if m.sum() < 10:
                break
            p = np.polyfit(tt[m] - t[i], seg[m], 1)
            r = seg - np.polyval(p, tt - t[i])
            s = 1.4826 * np.median(np.abs(r[m] - np.median(r[m])))
            if s <= 1e-12:
                break
            m = np.abs(r - np.median(r[m])) < 3 * s
        if p is None or m.sum() < 10:
            continue
        p = np.polyfit(tt[m] - t[i], seg[m], 1)
        r = seg - np.polyval(p, tt - t[i])
        s = 1.4826 * np.median(np.abs(r[m] - np.median(r[m])))
        if s <= 1e-12:
            continue
        z[i] = (x[i] - np.polyval(p, 0.0)) / s
    return z


def load_scen(path, repair=REPAIR, med=MED, hard_gates=HARD_GATES):
    """Load one 5 Hz tracking cache and apply the frozen native-CCD gates."""
    path = Path(path)
    if not path.exists():
        return None
    out = {}
    with np.load(path, allow_pickle=False) as d:
        prns = [int(x) for x in d["prns"]]
        for prn in prns:
            t = d[f"P{prn}_t"]
            code = d[f"P{prn}_code_m"]
            car = d[f"P{prn}_car_m"]
            ccd = code - car
            ccd = ccd - np.median(ccd[:20])

            n_fix = 0
            if repair:
                src = ccd.copy()
                for i in range(src.size):
                    lo = max(0, i - 20)
                    seg = src[lo:i + 1]
                    if seg.size < 10:
                        continue
                    median = np.median(seg)
                    mad = 1.4826 * np.median(np.abs(seg - median))
                    if mad > 1e-9 and abs(src[i] - median) > 3.0 * mad:
                        ccd[i] = median
                        n_fix += 1

            if med > 1:
                src = ccd.copy()
                h = med // 2
                for i in range(src.size):
                    lo, hi = max(0, i - h), min(src.size, i + h + 1)
                    ccd[i] = np.median(src[lo:hi])

            dt = np.median(np.diff(t))
            rate = np.gradient(ccd, dt)
            k = max(1, int(round(1.0 / dt)))
            rate = np.convolve(rate, np.ones(k) / k, mode="same")
            cn0 = d[f"P{prn}_cn0"]

            valid = cn0 > 30.0
            bad = np.where(~valid)[0]
            i = 0
            while i < bad.size:
                j = i
                while j + 1 < bad.size and bad[j + 1] == bad[j] + 1:
                    j += 1
                if j - i + 1 >= 5:
                    valid[bad[i]:bad[j] + 11] = False
                i = j + 1

            dstep = np.abs(np.diff(ccd))
            glitches = np.where(dstep > 10.0)[0]
            if hard_gates:
                for i in glitches:
                    valid[i:i + 6] = False

            rate_raw = np.abs(np.diff(ccd)) / 0.2
            rs = np.convolve(rate_raw, np.ones(10) / 10, mode="same")
            r_bad = np.where(rs > 20.0)[0]
            if hard_gates:
                for i in r_bad:
                    valid[i:i + 5] = False

            out[prn] = {
                "t": t, "ccd": ccd, "ccd_rate": rate, "cn0": cn0,
                "valid": valid, "n_low": int(bad.size),
                "n_glitch": int(glitches.size), "n_fast": int(r_bad.size),
                "n_fix": int(n_fix),
            }
    return out


def zmat(data, feat="ccd_detrend"):
    """Return time and one robust-z column per PRN; masked samples become NaN."""
    ts = None
    cols = []
    for prn in sorted(data):
        t = data[prn]["t"]
        if ts is None:
            ts = t
        n = min(ts.size, t.size)
        ts = ts[:n]
        x = data[prn]["ccd"] if feat == "ccd_detrend" else data[prn][feat]
        z = detrend_z(t[:n], x[:n]) if feat == "ccd_detrend" else rolling_z(t[:n], x[:n])
        z = z[:n].copy()
        z[~data[prn]["valid"][:n]] = np.nan
        cols.append(z[:n])
    matrix = np.column_stack(cols) if cols else np.zeros((ts.size, 0))
    return ts, matrix


def rolling_z(t, x, w=W_S, min_n=MIN_N):
    """Causal rolling median/MAD z-score retained for feature-level checks."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    z = np.full(x.shape, np.nan)
    for i in range(x.size):
        lo = np.searchsorted(t, t[i] - w, side="left")
        seg = x[lo:i]
        seg = seg[np.isfinite(seg)]
        if seg.size < min_n:
            continue
        median = np.median(seg)
        mad = 1.4826 * np.median(np.abs(seg - median))
        if mad <= 1e-12:
            continue
        z[i] = (x[i] - median) / mad
    return z


def native_max_abs_z(data):
    """Two-PRN max(abs(z)); all-NaN epochs remain NaN without warnings."""
    ts, matrix = zmat(data, "ccd_detrend")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        score = np.nanmax(np.abs(matrix), axis=1)
    return ts, score
