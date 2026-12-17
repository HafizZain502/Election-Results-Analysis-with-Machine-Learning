"""Known-answer checks for evaluate.py (retrospective analysis, not a forecast)."""
import pandas as pd
import pytest

import evaluate as ev


@pytest.fixture(scope="module")
def df():
    return ev.load()


def test_shape_and_constant_target(df):
    assert df.shape == (21643, 28)
    assert df.groupby(["territoryName", "Party"])["FinalMandates"].nunique().max() == 1


def test_districts_drop_national_rows_and_sum_to_226_seats(df):
    d = ev.districts(df)
    assert ev.NATIONAL not in set(d.territoryName)
    assert d.territoryName.nunique() == 20
    assert d.groupby(["territoryName", "Party"]).FinalMandates.first().sum() == 226
    # district size is fixed through the night
    assert d.groupby("territoryName").district_seats.nunique().max() == 1
    assert d.counted_share.between(0, 1).all()


def test_random_row_split_leaks_every_party_district(df):
    h = ev.historical_replay(df)
    assert h["test_party_districts_also_in_training"] == "403 of 403"
    assert h["random_forest_r2"] > 0.9999  # the notebook's near-perfect score replays


def test_bucket_errors():
    frame = pd.DataFrame({"bucket": ["a", "a", "b"], "FinalMandates": [2, 1, 0], "p": [2, 2, 0.4]})
    rows = {r["counted"]: r for r in ev.by_bucket(frame, "p")}
    assert rows["a"]["mae_seats"] == pytest.approx(0.5)
    assert rows["a"]["share_exact"] == pytest.approx(0.5)
    assert rows["b"]["share_exact"] == 1.0


def test_features_are_known_at_snapshot_time():
    assert "FinalMandates" not in ev.NUMERIC
    assert set(ev.NUMERIC) <= {"Hondt", "Mandates", "validVotesPercentage", "counted_share", "district_seats"}
