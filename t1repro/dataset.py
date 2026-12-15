"""Locate and validate the external derived-feature directory.

The repository does not redistribute TEXBAT-derived features. This module
produces one actionable message instead of a stack trace when the data is
missing, and it verifies that a supplied directory has the expected shape.

Paths are read from ``t1repro.constants`` at call time, so setting
``T1REPRO_DATA`` (or reloading ``constants``) takes effect without reimporting
this module.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import constants

DATA_HELP = """\
The derived feature caches are not redistributed with this repository.

Obtain them, then point the code at the directory:

  python reproduce.py --data-dir "<path-to-data>"
  # or, for every entry point in the session:
  set T1REPRO_DATA=<path-to-data>        (cmd)
  $env:T1REPRO_DATA="<path-to-data>"     (PowerShell)

The directory must contain:
  real/       8 files   (cleanStatic, cleanDynamic, ds1-ds4, ds7, ds8)
  ccd_track/  8 files   (same scenario names)
  train/     11 files   (power-matched synthetic caches, *_pm.npz)

DATA_MANIFEST.json lists every expected file with its byte count, SHA-256 hash,
array names, shapes, and dtypes. Verify a received copy with:

  python -m t1repro.manifest --data-dir "<path-to-data>"
"""


def set_data_dir(path):
    """Point this process at a data directory before other modules load."""
    if path is None:
        return constants.DATA
    resolved = Path(path).expanduser().resolve()
    os.environ["T1REPRO_DATA"] = str(resolved)
    constants.DATA = resolved
    constants.REAL_DIR = resolved / "real"
    constants.CCD_DIR = resolved / "ccd_track"
    constants.TRAIN_DIR = resolved / "train"
    return resolved


def _resolve(data_dir):
    if data_dir is None:
        return constants.DATA
    return Path(data_dir).expanduser().resolve()


def describe_layout(data_dir=None):
    target = _resolve(data_dir)
    return {
        "data_dir": str(target),
        "exists": target.is_dir(),
        "subdirs": {
            name: {
                "path": str(target / name),
                "expected": expected,
                "found": (
                    len(list((target / name).glob("*.npz")))
                    if (target / name).is_dir() else 0
                ),
            }
            for name, expected in constants.DATA_LAYOUT.items()
        },
    }


def problems(data_dir=None):
    """Return human-readable problems; an empty list means the layout is usable."""
    target = _resolve(data_dir)
    found = []
    if not target.is_dir():
        found.append(f"data directory not found: {target}")
        return found
    for name, expected in constants.DATA_LAYOUT.items():
        directory = target / name
        if not directory.is_dir():
            found.append(f"missing subdirectory: {directory}")
            continue
        count = len(list(directory.glob("*.npz")))
        if count != expected:
            found.append(f"{directory}: expected {expected} NPZ files, found {count}")
    return found


def require_data(data_dir=None):
    """Exit with guidance when the external data directory is unusable."""
    target = _resolve(data_dir)
    found = problems(target)
    if not found:
        return target
    detail = "\n".join(f"  - {item}" for item in found)
    raise SystemExit(f"{DATA_HELP}\nDetected problems:\n{detail}\n")


def manifest_entries():
    with open(constants.DATA_MANIFEST, "r", encoding="utf-8") as f:
        return json.load(f)