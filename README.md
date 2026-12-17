# Evaluating Models on Portugal's 2019 Election Results

On election night, how close is the partial count to each party's final seats in a district, and can a model trained on other districts do better than the count itself? This study uses the live results feed from Portugal's 2019 legislative election. The original version (December 2023, a machine-learning course assessment) reported near-perfect scores. The December 2026 re-evaluation explains why those scores were optimistic, then compares a model against the simplest honest baseline: the feed's own running D'Hondt seat allocation.

This is a retrospective look at one past election night. It is not a validated forecasting method and takes no position on any party.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/seat-error-dark.svg">
  <img alt="Line chart of mean seat error per party against the share of parishes counted. The running D'Hondt allocation falls from 0.18 seats with under 25% counted to almost zero at 90-100%. A random forest tested on unseen districts is worse at every stage, from 0.26 down to 0.06 seats." src="assets/seat-error-light.svg" width="720">
</picture>

| Parishes counted in the district | Running D'Hondt: mean error (seats) | Running D'Hondt: party results exactly right | Random forest, unseen district: mean error (seats) |
|---|---|---|---|
| under 25% | 0.18 | 87% | 0.26 |
| 25–50% | 0.06 | 95% | 0.12 |
| 50–75% | 0.05 | 95% | 0.16 |
| 75–90% | 0.03 | 97% | 0.13 |
| 90–100% | 0.00 | 99.8% | 0.06 |

**Finding:** the running D'Hondt allocation in the feed was closer to the final seats than the model at every stage of the count. With under a quarter of parishes counted, it already matched the final seat count for 87% of party-district rows. The model learned from other districts and did not transfer well to the largest ones; its errors were highest in Lisboa and Porto.

## Why the original scores were near-perfect

The feed contains up to 54 snapshots per party per territory, and every snapshot carries the same final seat total. In the notebook's random row split, all 403 party-territory pairs in the test rows also appear in the training rows, so the model only had to recognise them. With the same leak and the snapshot-time features used here, a random forest's error drops to 0.008 seats, far better than the live count, and meaningless. The national rows also repeat the district totals.

Method ([`evaluate.py`](evaluate.py)):

- **Unit:** one party in one district at one snapshot; the national aggregate rows are dropped (20,509 rows, 20 districts, 226 seats). The four seats elected abroad are not in the data.
- **Inputs, all known at the snapshot:** running D'Hondt allocation, seats already confirmed, valid-vote share, share of parishes counted, district size and party.
- **Validation:** leave one district out, so every prediction is for a district the model never saw.

## Historical results (December 2023)

The original notebook reported test R² of 0.99999 for a random forest, 0.99998 for a decision tree, 0.9994 for gradient boosting, 0.994 for linear regression, 0.887 for k-nearest neighbours and 0.285 for an SVM. Those scores came from a random split over label-encoded columns. The forest result replays today. The linear-regression figure does not replay exactly (0.989), because the encoded feature matrix is numerically ill-conditioned. Full table and notes: [docs/historical-results.md](docs/historical-results.md).

Original files, unchanged: [`Election Results Analysis.ipynb`](Election%20Results%20Analysis.ipynb) and its HTML export [`Election Results Analysis.html`](Election%20Results%20Analysis.html).

## Data

[`portugal.csv`](portugal.csv): 21,643 rows and 28 columns from the [Real-time Election Results: Portugal 2019](https://archive.ics.uci.edu/dataset/513/real+time+election+results+portugal+2019) dataset in the UCI Machine Learning Repository. It records 54 snapshots of the count, taken from 20:10 on 6 October to 00:35 on 7 October 2019, for 20 districts plus the national total and 21 parties or coalitions. Columns include votes, vote shares, blank and null votes, parish counts, results from the previous election (`pre.*`), the running `Hondt` allocation and `FinalMandates`.

Limitations: one election, 20 districts and a model with default-style settings. Party names are kept as published. Nothing here says how any party or district will vote in future.

## Reproduce

```bash
python -m pip install -r requirements.txt
python evaluate.py              # writes results/metrics.json (about 1 minute)
python -m pytest -q             # 5 checks, including the random-split leak
python scripts/make_chart.py    # redraws assets/
```

Tested with Python 3.14.6, scikit-learn 1.9.0 and pandas 3.0.3.

No license file is included in this repository. Questions about reuse: [zainwaheed.com/contact](https://zainwaheed.com/contact/).

Course assessment by Hafiz Zain Waheed, re-evaluated in 2026. Thanks to the UCI Machine Learning Repository for publishing the dataset.
