# T1 TEXBAT Minimal Reproduction

Feature-level reproduction of the T1 static-scene GNSS spoofing-detection experiments. This repository publishes the code, frozen logistic-regression parameters, expected outputs, and a checksum manifest. **The TEXBAT-derived feature caches are not redistributed here**; obtain them separately (see `DATA.md`) and point the code at that directory.

## What this repository reproduces

- Five judges: C/N0 energy, absolute recording level, E/L shape, code–carrier divergence (CCD), and logistic regression (LR).
- Two OR fusions: energy + shape + CCD (OR3), and CCD + LR.
- Two explicitly separated operating points:
  - **Nominal 5%:** thresholds from cleanStatic `[80,250)`; static-control false-alarm rate (FAR) measured on ds1–ds4 `[20,90)`.
  - **Five-segment deployment/LOO:** thresholds from the pooled 95th percentile of cleanStatic and ds1–ds4 `[20,90)`, plus five leave-one-recording-out folds.
- Two window configurations: 5 s / 1 s stride and 1 s / 0.5 s stride.
- The separate native 5 Hz CCD path with Hampel repair, three quality gates, and five-sample persistence.
- Dynamic-clean negative-control FAR on cleanDynamic. No dynamic-attack detection claim is reproduced.

It does **not** include raw-IF acquisition/tracking, CNN training, T2/T3 experiments, the manuscript-writing framework, or internal review records.

## Quick start

Python 3.9–3.12. The numerical path needs only NumPy.

```bash
python -m venv .venv
# Activate .venv using your platform's usual command, then:
python -m pip install -r requirements.txt
```

Step 1 — place the derived features outside the repository, for example:

```text
<data-dir>/
  real/        8 files
  ccd_track/   8 files
  train/      11 files
```

Step 2 — run against that directory:

```bash
python reproduce.py --data-dir "<data-dir>"
```

Or set it once per session:

```powershell
$env:T1REPRO_DATA = "<data-dir>"
python reproduce.py
```

Without the data directory, `reproduce.py` stops immediately with the expected layout and both ways to supply it, rather than failing with a stack trace. A successful run writes `results/` and compares every field against `expected/`, ending with three `OK` lines.

| Generated file | Content |
|---|---|
| `summary.json` | Headline results, with operating points kept separate |
| `main_table.csv` | Per-method and per-scene results for both window widths |
| `MAIN_TABLE.md` | Human-readable main table |
| `recalib_5pct.json` | Five-segment deployment and LOO results, including native CCD |
| `fair_compare.json` | Nominal-5% comparison and static/dynamic control FAR |

Additional checks:

```bash
python -m unittest discover -s tests -v           # data-dependent test skips when caches are absent
python -m t1repro.manifest --data-dir "<data-dir>"   # verify hashes and array schemas
```

To refit and audit both LR models from the 11 synthetic training caches:

```bash
python -m pip install -r requirements-train.txt
python train_lr.py --check --data-dir "<data-dir>"
```

The original training configuration uses `LogisticRegression(max_iter=3000, C=0.5)` without feature scaling. It emits an LBFGS convergence warning at the iteration limit. The frozen JSON models deliberately preserve that configuration so the published numbers remain reproducible; increasing `max_iter` is a method change, not a reproduction fix. `train_lr.py --export` exists for intentional model updates and overwrites the frozen parameters.

## Headline results

| Operating point | Window | OR3 alarms | Worst delay | Important context |
|---|---|---:|---:|---|
| Five-segment deployment | 5 s / 1 s stride | 6/6 | 16.519 s, window centre | Equivalent online-available reading: 20.019 s after adding 3.5 s |
| Five-segment LOO | 5 s / 1 s stride | — | 16.519 s in four folds; 51.519 s when cleanStatic is held out | Fold-specific thresholds, not a single deploy threshold |
| Five-segment deployment | 1 s / 0.5 s stride | 6/6 | 51.519 s, window centre | Separate operating point and LR model |
| Nominal 5% | 5 s / 1 s stride | 6/6 | 7.519 s, window centre | Measured static-control FAR is 15%, not 5% |

The deployment pooled FAR is approximately 5.1% by construction and is an **in-sample** reading, not a held-out 5% guarantee. See `results/main_table.csv` for all seven rows and both window widths.

## Frozen decision definitions

| Scene | Onset (s) | Scene | Onset (s) |
|---|---:|---|---:|
| ds1 | 125.5 | ds4 | 114.4 |
| ds2 | 110.2 | ds7 | 110.0 |
| ds3 | 119.7 | ds8 | 110.0 |

For the main-window experiments, the first alarm is the centre of the first of two consecutive above-threshold windows at or after onset. Delay is that centre time minus onset. Energy, level, and shape use absolute deviations from calibration-pool medians. Each judge is normalized by its calibration-pool 95th percentile; an OR score is the maximum of its normalized members, followed by another 95th-percentile calibration on the fused score.

The main-window CCD path uses 60 s causal robust linear detrending and MAD normalization without the native-path gates. The native CCD path is a different decision unit and must not be substituted into the main-window table.

## Scope and interpretation

- The six static scenarios comprise four independent recordings (ds1–ds4) and two digital overlays on the cleanStatic parent recording (ds7/ds8). They are not six independent recordings.
- Only PRN3 and PRN6 are used at the raw-signal feature layer.
- LR and OR_CCD+LR involve within-recording training for ds1–ds4 and are reported as same-condition controls. Their independent-transfer evidence is limited to ds7/ds8.
- The absolute-level row is a counterexample. Its alarms follow recording level; its low alarm delay must not be read as validated fast detection.
- Dynamic results are negative-control FAR only. Dynamic attack onset and detection claims are outside this minimal reproduction.
- No SOTA or general deployment claim follows from these outputs.

## Data availability

The 27 derived NPZ files are not included. `DATA_MANIFEST.json` publishes each file's relative path, byte count, SHA-256 hash, array names, shapes, and dtypes, so a copy obtained from the authors can be verified byte for byte before running the code. `DATA.md` records provenance, licensing boundaries, and the procedure to regenerate the caches from TEXBAT.

TEXBAT itself is provided by the University of Texas at Austin Radionavigation Laboratory:

- https://rnl.ae.utexas.edu/texbat/
- T. E. Humphreys, J. A. Bhatti, D. P. Shepard, and K. D. Wesson, “The Texas Spoofing Test Battery: Toward a Standard for Evaluating GPS Signal Authentication Techniques,” ION GNSS 2012, pp. 3569–3583.
- T. E. Humphreys, “TEXBAT Data Sets 7 and 8,” technical note, 2016.

## Repository map

```text
t1repro/            CCD, feature, calibration, reporting, checksum, and data-location code
model/              Transparent LR coefficients for the 5 s and 1 s windows
expected/           Frozen original outputs used as the acceptance baseline
tests/              Fast contract tests (data checks skip without the caches)
DATA_MANIFEST.json  27 file hashes and array schemas for the external data
reproduce.py        Full reproduction and numerical comparison
train_lr.py         Optional LR refit/provenance audit
```

Before release, update `CITATION.cff` with the final author list or an anonymous placeholder. Validation history is in `VALIDATION.md`.

## Code license

MIT; see `LICENSE`. The license covers this repository's original code. It does not cover TEXBAT recordings or derived features, which are not distributed here.