"""未来の結果をでたらめに書き換えても、過去の特徴量が変わらないことを確かめる。"""
import pandas as pd

from keiba.features import build_features, prior_mean
from keiba.rating import pre_race_rating
from keiba.sample_data import make


def test_features_ignore_results_from_race_day_onward():
    r, i, _ = make(years=range(2020, 2022), days=10)
    cut = i["date"].sort_values().iloc[len(i) // 2]
    late = r["race_id"].isin(i.loc[i["date"] >= cut, "race_id"])
    r2 = r.copy()
    r2.loc[late, ["finish", "time_s", "last3f", "prize", "odds"]] = [9, 999.0, 99.0, 9999.0, 99.0]
    a, cols = build_features(r, i)
    b, _ = build_features(r2, i)
    pd.testing.assert_frame_equal(a.loc[a["date"] <= cut, cols], b.loc[b["date"] <= cut, cols])


def test_odds_and_results_are_not_features():
    _, cols = build_features(*make(years=range(2020, 2021), days=5)[:2])
    assert not {"odds", "popularity", "finish", "time_s", "last3f", "prize", "win", "top3"} & set(cols)


def test_prior_mean_excludes_same_day():
    d = pd.DataFrame({"k": ["a"] * 3, "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-02"]), "v": [1, 0, 0]})
    assert prior_mean(d, ["k"], "v", 1, 0.5).tolist() == [0.5, 0.75, 0.75]


def test_rating_is_updated_only_after_the_day_ends():
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"] * 4 + ["2020-01-02"] * 2), "race_id": list("aabbcc"),
                      "horse_id": ["x", "y", "x", "z", "x", "y"], "finish": [1, 2, 1, 2, 1, 2]})
    out = pre_race_rating(d, "horse_id", k=0.5)
    assert (out[:4] == 0).all() and out[4] > 0 > out[5]
