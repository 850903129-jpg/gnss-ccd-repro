# Validation record

Validation date: 2026-12-15 (data-exclusion revision); original run 2026-12-14

## Reference environment

- Windows, Python 3.9.23
- NumPy 2.0.2
- scikit-learn 1.6.1 (only for the optional LR refit audit)

## Checks performed

Data was moved to an external directory before these runs, so both the "no data" and "with data" paths were exercised.

| Check | Result |
|---|---|
| `reproduce.py` with no data directory | Stopped with the layout guidance and a non-zero exit code; no stack trace |
| `reproduce.py --data-dir <external>` | Passed |
| `recalib_5pct.json` versus frozen original output | Recursive field comparison passed |
| `fair_compare.json` versus frozen original output | Recursive field comparison passed |
| `summary.json` versus frozen original summary | Recursive field comparison passed |
| `unittest discover` with no data | 9 tests: 8 passed, 1 skipped (data contract) |
| `unittest discover` with data | 9 tests passed |
| `t1repro.manifest --data-dir <external>` | `Data manifest OK: 27 files`; paths, sizes, SHA-256 hashes, shapes, and dtypes all matched |
| `train_lr.py --check --data-dir <external>` | Both models passed; max coefficient difference 0.0 and intercept difference 0.0 |
| `T1REPRO_DATA` environment variable path | Same results as the `--data-dir` flag |
| Raw `.bin` files in release tree | 0 |
| `.npz` files in release tree | 0 |
| Embedded absolute local paths in NPZ string arrays | 0 |

The full run reproduced OR3 at the five-segment deployment point with 6/6 reported static scenes and a worst window-centre delay of 16.518997192382812 s. The cleanStatic-held-out fold gave 51.51899719238281 s; the other four folds gave 16.518997192382812 s. The nominal-5% comparison gave a worst delay of 7.5189971923828125 s and a measured static-control FAR of 0.15.

## Expected warning

Both LR refits emit the original LBFGS iteration-limit warning. This is disclosed in `README.md`; the frozen model and evaluation preserve the original `max_iter=3000` configuration. The main NumPy-only reproduction does not refit LR and does not emit this scikit-learn warning.

## Release limitations

This validation establishes feature-level numerical reproduction on the reference environment when the derived features are supplied. It does **not** establish:

- that the repository alone is runnable without the external data directory;
- raw-IF regeneration from TEXBAT recordings;
- redistribution rights for the derived caches (they are not distributed);
- anonymous-submission compliance;
- identical results under arbitrary dependency versions.