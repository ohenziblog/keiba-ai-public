"""対戦相手の強さを加味した実力の点数 (Elo を多頭立てに広げたもの)。

各レースの「発走前の点数」を返し、更新はその日の全レースが終わってから行う。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pre_race_rating(df: pd.DataFrame, who: str, k: float, scale: float = 1.0) -> np.ndarray:
    """df は date, race_id の順に並んでいること。finish が欠損 (中止など) の馬は最下位として扱う。"""
    ids, _ = pd.factorize(df[who])
    race = df["race_id"].to_numpy()
    date = df["date"].to_numpy()
    fin = df["finish"].fillna(99).to_numpy(dtype=float)
    starts = np.flatnonzero(np.r_[True, race[1:] != race[:-1]])
    ends = np.r_[starts[1:], len(df)]
    rating = np.zeros(ids.max() + 1)
    delta = np.zeros_like(rating)
    out = np.empty(len(df))
    touched: list[np.ndarray] = []
    today = None
    for s, e in zip(starts, ends):
        if date[s] != today:
            for t in touched:  # 前日までの結果だけを反映
                rating[t] += delta[t]
                delta[t] = 0.0
            touched, today = [], date[s]
        i = ids[s:e]
        r = rating[i]
        out[s:e] = r
        if e - s < 2:
            continue
        expect = 1 / (1 + np.exp(-(r[:, None] - r[None, :]) / scale))
        f = fin[s:e]
        actual = (f[:, None] < f[None, :]) + 0.5 * (f[:, None] == f[None, :])
        np.add.at(delta, i, k * (actual - expect).sum(axis=1) / (e - s - 1))
        touched.append(i)
    return out
