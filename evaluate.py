"""Retrospective evaluation of seat predictions on Portugal's 2019 live results feed.

This is an analysis of one past election night, not a validated forecasting
method, and it takes no position on any party.

Unit of analysis: one party in one district at one snapshot of the count.
Target: FinalMandates, the seats that party finally won in that district.

1. Validates portugal.csv and drops the national aggregate rows
   ("Território Nacional"), which double-count the 20 districts.
2. Replays the notebook: label-encoded columns, random row split, near-perfect R2.
3. Shows why that is optimistic: every party-district appears in up to 54
   snapshots with the same final seats, so a random row split puts the answer
   for a test row into the training rows.
4. Leakage-aware version: only information available at the snapshot (running
   D'Hondt allocation, vote share, share of parishes counted, district size,
   seats already confirmed, party), leave-one-district-out validation, and the
   running D'Hondt allocation itself as the baseline.

Run:  python evaluate.py   (writes results/metrics.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "portugal.csv"
NATIONAL = "Território Nacional"
TARGET = "FinalMandates"
SEED = 42
NUMERIC = ["Hondt", "Mandates", "validVotesPercentage", "counted_share", "district_seats"]
BUCKETS = [0, 0.25, 0.5, 0.75, 0.9, 1.0001]
BUCKET_LABELS = ["under 25%", "25-50%", "50-75%", "75-90%", "90-100%"]


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape != (21643, 28):
        raise ValueError(f"Unexpected shape {df.shape}")
    if df.groupby(["territoryName", "Party"])[TARGET].nunique().max() != 1:
        raise ValueError("FinalMandates should be constant within a party-district")
    return df


def districts(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.territoryName != NATIONAL].copy()
    d["counted_share"] = d.numParishesApproved / d.numParishes
    d["district_seats"] = d.totalMandates + d.availableMandates
    d["bucket"] = pd.cut(d.counted_share, BUCKETS, labels=BUCKET_LABELS, right=False)
    return d


def model() -> Pipeline:
    prep = ColumnTransformer([("num", "passthrough", NUMERIC),
                              ("party", OneHotEncoder(handle_unknown="ignore"), ["Party"])])
    return Pipeline([("prep", prep),
                     ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                                  random_state=SEED, n_jobs=-1))])


def historical_replay(df: pd.DataFrame) -> dict:
    """Notebook cells 12 and 45-61: every column label-encoded, random 80/20 split."""
    data = df.copy()
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = LabelEncoder().fit_transform(data[col])
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    lr = LinearRegression().fit(X_tr, y_tr).predict(X_te)
    rf = RandomForestRegressor(random_state=0, n_jobs=-1).fit(X_tr, y_tr).predict(X_te)
    pairs = set(zip(df.loc[X_te.index, "territoryName"], df.loc[X_te.index, "Party"]))
    train_pairs = set(zip(df.loc[X_tr.index, "territoryName"], df.loc[X_tr.index, "Party"]))
    return {
        "linear_regression_r2": float(r2_score(y_te, lr)),
        "linear_regression_mse": float(np.mean((y_te - lr) ** 2)),
        "random_forest_r2": float(r2_score(y_te, rf)),
        "test_party_districts_also_in_training": f"{len(pairs & train_pairs)} of {len(pairs)}",
        "notebook_reported": {"linear_regression_r2": 0.99434, "linear_regression_mse": 0.32520,
                              "random_forest_r2": 0.99999, "decision_tree_r2": 0.99998},
    }


def by_bucket(frame: pd.DataFrame, pred_col: str) -> list[dict]:
    rows = []
    for label, g in frame.groupby("bucket", observed=True):
        err = (g[pred_col] - g[TARGET]).abs()
        rows.append({"counted": str(label), "rows": int(len(g)), "mae_seats": float(err.mean()),
                     "share_exact": float((err < 0.5).mean())})
    return rows


def leave_one_district_out(d: pd.DataFrame) -> dict:
    d = d.copy()
    d["pred_model"] = np.nan
    for tr, te in GroupKFold(n_splits=d.territoryName.nunique()).split(d, groups=d.territoryName):
        m = model().fit(d.iloc[tr][NUMERIC + ["Party"]], d.iloc[tr][TARGET])
        d.iloc[te, d.columns.get_loc("pred_model")] = m.predict(d.iloc[te][NUMERIC + ["Party"]])
    d["pred_model_rounded"] = d["pred_model"].round()
    d["pred_hondt"] = d["Hondt"]
    # Random-row comparison with the same features: the leak, not the features, drives it
    X_tr, X_te = train_test_split(d, test_size=0.2, random_state=SEED)
    rand = model().fit(X_tr[NUMERIC + ["Party"]], X_tr[TARGET]).predict(X_te[NUMERIC + ["Party"]])
    early = d[d.counted_share < 0.25]
    return {
        "rows": int(len(d)), "districts": int(d.territoryName.nunique()),
        "overall": {
            "running_dhondt_mae": float(mean_absolute_error(d[TARGET], d.pred_hondt)),
            "model_mae": float(mean_absolute_error(d[TARGET], d.pred_model)),
            "model_rounded_mae": float(mean_absolute_error(d[TARGET], d.pred_model_rounded)),
        },
        "first_quarter_of_count": {
            "rows": int(len(early)),
            "running_dhondt_mae": float(mean_absolute_error(early[TARGET], early.pred_hondt)),
            "model_mae": float(mean_absolute_error(early[TARGET], early.pred_model)),
        },
        "by_counted_share": {"running_dhondt": by_bucket(d, "pred_hondt"),
                             "model_leave_one_district_out": by_bucket(d, "pred_model")},
        "same_features_random_row_split_mae": float(mean_absolute_error(X_te[TARGET], rand)),
        "worst_districts_model": (d.assign(err=(d.pred_model - d[TARGET]).abs())
                                  .groupby("territoryName")["err"].mean().sort_values(ascending=False)
                                  .head(5).round(3).to_dict()),
    }


def main() -> dict:
    df = load()
    d = districts(df)
    out = {
        "dataset": {"rows": int(len(df)), "district_rows": int(len(d)),
                    "snapshots": int(df.TimeElapsed.nunique()),
                    "seats_in_data": int(df[df.territoryName != NATIONAL]
                                         .groupby(["territoryName", "Party"])[TARGET].first().sum())},
        "historical_replay": historical_replay(df),
        "leave_one_district_out": leave_one_district_out(d),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
