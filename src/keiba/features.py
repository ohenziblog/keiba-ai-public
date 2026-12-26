"""発走前に分かる情報だけで特徴量を作る。

規則: 過去の集計は必ず「前日まで」。同じ日の別レースの結果も使わない。
単勝オッズ・人気は特徴量に入れない (市場との比較用に列だけ残す)。
"""
from __future__ import annotations

import pandas as pd

CATEGORICAL = ["venue", "surface", "going", "sex"]


def prior_mean(df: pd.DataFrame, keys: list[str], value: str, weight: float, base: float) -> pd.Series:
    """keys ごとの、前日までの平均 (件数が少ないときは base に寄せる)。"""
    day = df.groupby(keys + ["date"], observed=True)[value].agg(["sum", "count"])
    cum = day.groupby(level=list(range(len(keys))), observed=True).cumsum() - day
    rate = (cum["sum"] + weight * base) / (cum["count"] + weight)
    return df.merge(rate.rename("_prior").reset_index(), on=keys + ["date"], how="left")["_prior"].set_axis(df.index)


def build_features(results: pd.DataFrame, infos: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    d = results.merge(infos.drop(columns="file_year"), on="race_id", validate="m:1")
    d = d[~d["status"].isin(["scratched", "excluded"])]
    num = d.select_dtypes("number").columns
    d = d.astype({c: "float64" for c in num})  # 欠損可の型と混ざると比較結果が欠損になるため統一
    d["surface"] = d["surface"].where(d["surface"].isin(["芝", "ダート"]), "障害")
    d = d.sort_values(["date", "race_id", "number"], ignore_index=True)
    d["win"] = (d["finish"] == 1).astype(int)
    d["top3"] = (d["finish"] <= 3).astype(int)
    d["field"] = d.groupby("race_id")["number"].transform("size")
    d["rank_pct"] = (d["finish"] - 1) / (d["field"] - 1).clip(lower=1)

    # 走破タイムを、同じ条件の「前日までの平均」との差 (1000m あたりの秒) に直す
    d["pace"] = d["time_s"] / d["distance"] * 1000
    par = prior_mean(d, ["venue", "surface", "distance", "going"], "pace", 0.0, 0.0)
    d["speed"] = par - d["pace"]

    h = d.groupby("horse_id")
    past = {f"prev_{c}": h[c].shift(1) for c in ["rank_pct", "speed", "last3f", "distance", "carried", "prize"]}
    d = d.assign(**past)
    d["runs"] = h.cumcount()
    d["rest_days"] = (d["date"] - h["date"].shift(1)).dt.days
    d["dist_change"] = d["distance"] - d["prev_distance"]
    for c in ["win", "top3", "prize"]:
        d[f"h_{c}"] = (h[c].cumsum() - d[c]) / d["runs"].where(d["runs"] > 0)
    for c in ["rank_pct", "speed"]:
        d[f"h_{c}_5"] = d.groupby("horse_id")[f"prev_{c}"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    d["h_speed_max"] = d.groupby("horse_id")["prev_speed"].cummax()
    d["hs_top3"] = prior_mean(d, ["horse_id", "surface"], "top3", 3, 0.21)
    for who in ["jockey_id", "trainer_id"]:
        d[f"{who[:-3]}_win"] = prior_mean(d, [who], "win", 50, 0.07)
        d[f"{who[:-3]}_top3"] = prior_mean(d, [who], "top3", 50, 0.21)

    base = ["runs", "rest_days", "dist_change", "prev_rank_pct", "prev_speed", "prev_last3f", "prev_prize",
            "h_win", "h_top3", "h_prize", "h_rank_pct_5", "h_speed_5", "h_speed_max", "hs_top3",
            "jockey_win", "jockey_top3", "trainer_win", "trainer_top3"]
    g = d.groupby("race_id")
    rel = {f"{c}_rel": d[c] - g[c].transform("mean") for c in base[3:] + ["carried", "weight"]}
    d = d.assign(**rel)
    for c in CATEGORICAL:
        d[c] = d[c].astype("category")
    cols = base + list(rel) + ["frame", "number", "age", "carried", "weight", "weight_diff", "distance", "field"] + CATEGORICAL
    return d, cols
