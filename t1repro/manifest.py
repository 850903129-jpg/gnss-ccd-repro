"""Create or verify checksums and array schemas for the external data directory.

``DATA_MANIFEST.json`` lives in the repository so reviewers can verify a copy of
the derived features they obtained separately. Paths inside the manifest are
written relative to the data directory with a stable ``data/`` prefix.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np

from . import constants
from .dataset import require_data


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path):
    arrays = {}
    with np.load(path, allow_pickle=False) as d:
        for key in d.files:
            value = d[key]
            arrays[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    return {
        "path": "data/" + path.relative_to(constants.DATA).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "arrays": arrays,
    }


def build_manifest():
    files = sorted(p for p in constants.DATA.rglob("*.npz") if p.is_file())
    return {
        "schema_version": 1,
        "created_at": "2026-12-14",
        "scope": "Derived feature caches only; no raw IF recordings",
        "file_count": len(files),
        "files": [describe(p) for p in files],
    }


def check_manifest():
    require_data()
    with open(constants.DATA_MANIFEST, "r", encoding="utf-8") as f:
        expected = json.load(f)
    actual = build_manifest()
    if actual != expected:
        expected_by_path = {x["path"]: x for x in expected["files"]}
        actual_by_path = {x["path"]: x for x in actual["files"]}
        missing = sorted(set(expected_by_path) - set(actual_by_path))
        unexpected = sorted(set(actual_by_path) - set(expected_by_path))
        changed = sorted(
            path for path in set(expected_by_path) & set(actual_by_path)
            if expected_by_path[path] != actual_by_path[path]
        )
        raise AssertionError(
            "Data manifest mismatch: "
            f"missing={missing}, unexpected={unexpected}, changed={changed}")
    return actual["file_count"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Directory holding real/, ccd_track/, and train/")
    parser.add_argument("--write", action="store_true",
                        help="Rebuild DATA_MANIFEST.json after an intentional data update")
    args = parser.parse_args(argv)
    if args.data_dir:
        os.environ["T1REPRO_DATA"] = str(args.data_dir.expanduser().resolve())
        importlib.reload(constants)
    if args.write:
        require_data()
        with open(constants.DATA_MANIFEST, "w", encoding="utf-8", newline="\n") as f:
            json.dump(build_manifest(), f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"Wrote {constants.DATA_MANIFEST}")
    else:
        print(f"Data manifest OK: {check_manifest()} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())