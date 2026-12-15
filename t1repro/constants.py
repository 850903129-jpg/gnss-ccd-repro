"""Shared experimental definitions. Keep these values explicit and frozen.

The derived feature caches are deliberately not redistributed with this
repository. Point ``T1REPRO_DATA`` at a local data directory, or pass
``--data-dir`` to the entry points, to run the numerical reproduction.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("T1REPRO_DATA", str(ROOT / "data"))).expanduser().resolve()
REAL_DIR = DATA / "real"
CCD_DIR = DATA / "ccd_track"
TRAIN_DIR = DATA / "train"
MODEL_DIR = ROOT / "model"
EXPECTED_DIR = ROOT / "expected"
DATA_MANIFEST = ROOT / "DATA_MANIFEST.json"

DATA_LAYOUT = {"real": 8, "ccd_track": 8, "train": 11}

RECS = ("cleanStatic", "ds1", "ds2", "ds3", "ds4")
SCENES = ("ds1", "ds2", "ds3", "ds4", "ds7", "ds8")
TWO_SIDED = ("pwr", "logp", "shape")
JUDGES = ("pwr", "logp", "shape", "ccd", "lr")
CLEAN = (20.0, 90.0)
NOMINAL_CALIB = (80.0, 250.0)
DYNAMIC_CONTROL = (20.0, 240.0)
ONSET = {
    "ds1": 125.5,
    "ds2": 110.2,
    "ds3": 119.7,
    "ds4": 114.4,
    "ds7": 110.0,
    "ds8": 110.0,
}
METHODS = {
    "能量(C/N0)": ("pwr",),
    "电平(log|P|)": ("logp",),
    "形状(E/L)": ("shape",),
    "CCD(z)": ("ccd",),
    "LR": ("lr",),
    "OR3(能量+形状+CCD)": ("pwr", "shape", "ccd"),
    "OR_CCD+LR": ("ccd", "lr"),
}
WINDOW_CONFIGS = (
    (250, 50, "5 s 窗 / 1 s 步", "5s"),
    (50, 25, "1 s 窗 / 0.5 s 步", "1s"),
)
CHANNEL_NAMES = (
    "log10_abs_P", "abs_E_over_abs_P", "abs_L_over_abs_P", "carrier_frequency",
    "code_phase_increment", "ccd_rate_pipeline_proxy", "C_N0",
)
FEATURE_NAMES = tuple(
    [f"mean_{name}_PRN3" for name in CHANNEL_NAMES]
    + [f"mean_{name}_PRN6" for name in CHANNEL_NAMES]
    + [f"std_{name}_PRN3" for name in CHANNEL_NAMES]
    + [f"std_{name}_PRN6" for name in CHANNEL_NAMES]
)
