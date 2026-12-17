# Historical results (original notebook, December 2023)

Source: stored outputs of [`Election Results Analysis.ipynb`](../Election%20Results%20Analysis.ipynb) and its HTML export
[`Election Results Analysis.html`](../Election%20Results%20Analysis.html), both kept unchanged.

All 28 columns were label-encoded and rows were split at random, 80/20 with `random_state=42` (cell 45). The target was `FinalMandates`.

| Model (cell) | Test MSE | Test R² |
|---|---|---|
| Linear regression (50) | 0.3252 | 0.9943 |
| Decision tree (53) | 0.0012 | 0.99998 |
| K-nearest neighbours (55) | 6.5195 | 0.8866 |
| Gradient boosting (57) | 0.0328 | 0.9994 |
| SVM (59) | 41.1150 | 0.2850 |
| Random forest (61) | 0.0007 | 0.99999 |

The prose summary in cell 62 quotes slightly different tree and forest numbers from an earlier run. The table uses the printed outputs.

## Status in December 2026

- The near-perfect forest score **replays** (R² 0.99999 with `random_state=0`; the notebook set no seed for the trees).
- Linear regression does **not** replay exactly: R² 0.989 and MSE 0.61 instead of 0.994 and 0.33. The label-encoded feature matrix has a condition number of about 1.5e18, so the least-squares solution depends on the numerical library version.

## Why the scores are optimistic

The file is a live results feed: each of 21 territories reports up to 54 snapshots during the count, and every row carries that party's final seat total. Under a random row split, **all 403 party-territory pairs in the test set also appear in the training set**, with the same target. The model only has to recognise the pair. The national aggregate rows ("Território Nacional") also repeat the district totals. The running D'Hondt allocation (`Hondt`) and confirmed seats (`Mandates`) converge to the target as counting finishes.

`evaluate.py` removes these shortcuts: only snapshot-time inputs, leave-one-district-out validation, and the feed's own running D'Hondt allocation as the baseline.
