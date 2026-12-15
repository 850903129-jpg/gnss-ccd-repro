# Data availability and provenance

## Status: not redistributed

This repository contains **no** TEXBAT recordings and **no** derived feature caches. The numerical reproduction reads a data directory supplied separately:

```bash
python reproduce.py --data-dir "<data-dir>"
# or
set T1REPRO_DATA=<data-dir>        (cmd)
$env:T1REPRO_DATA="<data-dir>"     (PowerShell)
```

`data/` is listed in `.gitignore`, so a stray copy inside the repository is not committed by accident.

## Source recordings

The caches were produced from the Texas Spoofing Test Battery (TEXBAT), University of Texas at Austin Radionavigation Laboratory.

- Official page: https://rnl.ae.utexas.edu/texbat/
- ds7/ds8 technical note: http://radionavlab.ae.utexas.edu/datastore/texbat/texbat_ds7_and_ds8.pdf
- T. E. Humphreys, J. A. Bhatti, D. P. Shepard, and K. D. Wesson, “The Texas Spoofing Test Battery: Toward a Standard for Evaluating GPS Signal Authentication Techniques,” ION GNSS 2012, pp. 3569–3583.

The original recordings are hundreds of gigabytes and are obtained from the official source, not from this repository.

## What the data directory must contain

```text
<data-dir>/
  real/        8 NPZ files: cleanStatic, cleanDynamic, ds1, ds2, ds3, ds4, ds7, ds8
  ccd_track/   8 NPZ files with the same scenario names
  train/      11 NPZ files: *_pm.npz power-matched synthetic caches
```

### `real/` — 50 Hz feature caches

| Array | Meaning |
|---|---|
| `X` | `(n_frame, 14)` float32 features at 50 Hz |
| `t` | Frame time in seconds |
| `y` | Legacy frame labels; first-alarm timing uses the frozen onset map, not these labels |
| `prns` | PRN identifiers represented by the two feature blocks |

The 14 channels are two PRNs × seven features: `log10|P|`, `|E|/|P|`, `|L|/|P|`, carrier frequency, code-phase increment, the pipeline's `ccd_rate` proxy, and C/N0. The `ccd_rate` proxy is dominated by carrier-frequency differences in this implementation and is not a physical CCD-rate measurement. Do not integrate it as CCD; the CCD judge uses `ccd_track/` instead.

### `ccd_track/` — 5 Hz tracking caches

Per available PRN: `P<prn>_t`, `P<prn>_code_m`, `P<prn>_car_m`, `P<prn>_cn0`, `P<prn>_f_car`.

Static scenes use PRN3 and PRN6. cleanDynamic has one available PRN in this feature layer; that is a data limitation, not a full-constellation result.

### `train/` — synthetic training caches

Power-matched synthetic injections on cleanStatic and ds1–ds4, used only to audit or refit the two LR models. ds7/ds8 are excluded from LR training. Each NPZ stores `X`, `y`, `t`, `prns`, and a JSON string in `attacks` describing injection events. Raw IF samples and the CNN training pipeline are not included.

## Integrity verification

`DATA_MANIFEST.json` in the repository root records every expected file's relative path, byte count, SHA-256 hash, array names, shapes, and dtypes — 27 entries in total. Verify a copy before running anything:

```bash
python -m t1repro.manifest --data-dir "<data-dir>"
```

Success prints `Data manifest OK: 27 files`. A mismatch reports which files are missing, unexpected, or changed. `allow_pickle=False` is used throughout; no NPZ file requires executable pickled objects.

## How to obtain the caches

1. **From the authors.** The caches total about 9 MB and can be provided on reasonable request, or through a private review link during peer review, together with `DATA_MANIFEST.json`.
2. **Regenerate from TEXBAT.** Re-running the acquisition and tracking pipeline on the official raw recordings reproduces `real/` and `ccd_track/`. That pipeline sits outside this minimal repository and is released separately as the full pipeline rather than duplicated here. Regenerated files should match the manifest hashes exactly when the frozen pipeline settings are used.

## Licensing boundary

The MIT `LICENSE` covers this repository's original code only. It does not relicense TEXBAT recordings or any derived feature caches.

Because the caches are not redistributed, this release needs no redistribution permission. If you later decide to publish them:

1. Confirm an applicable license or obtain explicit permission from the dataset maintainers.
2. Remove `data/` from `.gitignore`, place the caches under `data/`, and regenerate `DATA_MANIFEST.json`.
3. Update `README.md` so the quick start matches the new layout, and keep the required attribution with the data.
4. Treat it as a one-way decision: a published Git history cannot be un-published.