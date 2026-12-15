"""Serializable result tables and paper-oriented summaries."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .constants import METHODS, RECS, SCENES

OR3 = "OR3(能量+形状+CCD)"
LEVEL = "电平(log|P|)"


def builtin(value):
    if isinstance(value, dict):
        return {str(k): builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [builtin(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(builtin(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def finite_delays(delay_map):
    return [v for v in delay_map.values() if v is not None and math.isfinite(v)]


def make_main_rows(recalib):
    rows = []
    for label, window_s, stride_s in (("5 s 窗 / 1 s 步", 5.0, 1.0),
                                      ("1 s 窗 / 0.5 s 步", 1.0, 0.5)):
        deploy = recalib[label]["deploy"]
        for method in METHODS:
            delays = deploy["delay"][method]
            observed = finite_delays(delays)
            pooled_far = float(np.mean([deploy["far"][method][n] for n in RECS]))
            rows.append({
                "method": method,
                "window": label,
                "quantity": "alarm_delay" if method == LEVEL else "first_alarm_delay",
                "reported_scenes": len(observed),
                "total_scenes": len(SCENES),
                "worst_reported_delay_s": max(observed) if observed else None,
                "online_available_delay_s": (
                    max(observed) + window_s / 2 + stride_s if observed and method != LEVEL else None),
                "u_threshold": deploy["u_thr"][method],
                "pooled_in_sample_far": pooled_far,
                "scope": "counterexample_second_state" if method == LEVEL else "static_T1",
                **{f"delay_{scene}_s": delays[scene] for scene in SCENES},
            })
    return rows


def make_summary(recalib, fair):
    deploy5 = recalib["5 s 窗 / 1 s 步"]["deploy"]
    deploy1 = recalib["1 s 窗 / 0.5 s 步"]["deploy"]
    or3_delays5 = deploy5["delay"][OR3]
    or3_delays1 = deploy1["delay"][OR3]
    fold_ds8 = {
        held: recalib["5 s 窗 / 1 s 步"]["folds"][held]["ds78"][OR3]["ds8"]
        for held in RECS
    }
    fair_or3 = fair["OR_能量+形状+CCD"]
    summary = {
        "schema_version": 1,
        "scope": "T1 feature-level minimal reproduction; static attacks plus cleanDynamic FAR",
        "deploy_5s": {
            "or3_delays_s": or3_delays5,
            "or3_reported": len(finite_delays(or3_delays5)),
            "or3_total": len(SCENES),
            "or3_worst_delay_s": max(finite_delays(or3_delays5)),
            "or3_median_delay_s": float(np.median(finite_delays(or3_delays5))),
            "or3_online_available_delay_s": max(finite_delays(or3_delays5)) + 3.5,
            "or3_u_threshold": deploy5["u_thr"][OR3],
            "or3_pooled_in_sample_far": float(np.mean(
                [deploy5["far"][OR3][n] for n in RECS])),
            "n_calibration_windows": deploy5["n_calib"],
            "or3_fold_ds8_delay_s": fold_ds8,
        },
        "deploy_1s": {
            "or3_delays_s": or3_delays1,
            "or3_reported": len(finite_delays(or3_delays1)),
            "or3_total": len(SCENES),
            "or3_worst_delay_s": max(finite_delays(or3_delays1)),
            "or3_u_threshold": deploy1["u_thr"][OR3],
            "or3_pooled_in_sample_far": float(np.mean(
                [deploy1["far"][OR3][n] for n in RECS])),
            "n_calibration_windows": deploy1["n_calib"],
        },
        "nominal_5pct": {
            "or3_delays_s": fair_or3["first"],
            "or3_worst_delay_s": max(finite_delays(fair_or3["first"])),
            "or3_static_control_far": fair_or3["far_static_ctrl"],
            "or3_dynamic_far": fair_or3["far_dynamic"],
        },
        "native_ccd": {
            "old_threshold": recalib["CCD专项"]["old_thr"],
            "deploy_threshold": recalib["CCD专项"]["deploy"]["thr"],
            "old_far_by_recording": recalib["CCD专项"]["deploy"]["old_far"],
            "deploy_delay_s": recalib["CCD专项"]["deploy"]["delay"],
        },
    }
    return summary


def write_main_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(builtin(rows))


def write_main_markdown(path, rows):
    lines = [
        "# T1 main-window reproduction", "",
        "Delays are window-centre readings relative to each frozen onset. "
        "`—` means no qualifying alarm. The level row is a counterexample: "
        "its values are alarm delays, not validated detections.", "",
        "| Window | Method | Reported | Worst delay (s) | Online available (s) | Pooled in-sample FAR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        worst = row["worst_reported_delay_s"]
        online = row["online_available_delay_s"]
        lines.append(
            f"| {row['window']} | {row['method']} | {row['reported_scenes']}/{row['total_scenes']} "
            f"| {worst:.3f} | {online:.3f} | {100 * row['pooled_in_sample_far']:.2f}% |"
            if worst is not None and online is not None else
            f"| {row['window']} | {row['method']} | {row['reported_scenes']}/{row['total_scenes']} "
            f"| {'—' if worst is None else f'{worst:.3f}'} | — | {100 * row['pooled_in_sample_far']:.2f}% |"
        )
    lines += [
        "", "The 5 s online-available value adds W/2 + stride = 3.5 s. "
        "The pooled FAR is an in-sample construction at the deployment threshold, "
        "not a held-out 5% guarantee.", "",
    ]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def write_results(out_dir, recalib, fair):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = make_main_rows(recalib)
    summary = make_summary(recalib, fair)
    write_json(out_dir / "recalib_5pct.json", recalib)
    write_json(out_dir / "fair_compare.json", fair)
    write_json(out_dir / "summary.json", summary)
    write_main_csv(out_dir / "main_table.csv", rows)
    write_main_markdown(out_dir / "MAIN_TABLE.md", rows)
    return summary
