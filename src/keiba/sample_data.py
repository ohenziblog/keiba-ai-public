"""動作確認用の架空データを作る。馬名・成績・オッズはすべて乱数で、実在のものではない。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make(seed: int = 0, years: range = range(2008, 2024), days: int = 50, races: int = 6, field: int = 10):
    rng = np.random.default_rng(seed)
    n_h, n_j = 1500, 80
    skill, jockey = rng.normal(0, 0.8, n_h), rng.normal(0, 0.3, n_j)
    res, inf, pay = [], [], []
    for y in years:
        for k, day in enumerate(sorted(rng.choice(360, days, replace=False))):
            date = pd.Timestamp(y, 1, 1) + pd.Timedelta(int(day), unit="D")
            runners = rng.permutation(n_h)[: races * field].reshape(races, field)
            for n, h in enumerate(runners):
                rid = f"{y}01{k:04d}{n + 1:02d}"
                dist, j = int(rng.choice([1200, 1600, 2000])), rng.choice(n_j, field, replace=False)
                power = skill[h] + jockey[j]
                order = np.argsort(np.argsort(-(power + rng.gumbel(size=field)))) + 1
                p = np.exp(power + rng.normal(0, 0.2, field))
                odds = np.maximum(1.0, np.round(0.8 / (p / p.sum()), 1))
                time_s = dist / 16.5 - power * 0.3 + order * 0.15 + rng.normal(0, 0.1, field)
                inf.append((rid, date, dist, rng.choice(["芝", "ダート"]), "良", "晴", "01", y))
                for i in range(field):
                    res.append((rid, f"h{h[i]}", f"j{j[i]}", f"t{h[i] % 60}", i + 1, order[i], "finished", i // 2 + 1, "牡", 4,
                                55.0, round(time_s[i], 1), 35.0, 480, 0, max(0.0, 600.0 - 120 * order[i]), odds[i],
                                int((odds < odds[i]).sum()) + 1, y))
                w = int(np.argmin(order))
                pay.append((rid, "win", w + 1, round(odds[w] * 100)))
    r = pd.DataFrame(res, columns=["race_id", "horse_id", "jockey_id", "trainer_id", "number", "finish", "status", "frame", "sex", "age",
                                   "carried", "time_s", "last3f", "weight", "weight_diff", "prize", "odds", "popularity", "file_year"])
    i = pd.DataFrame(inf, columns=["race_id", "date", "distance", "surface", "going", "weather", "venue", "file_year"])
    return r, i, pd.DataFrame(pay, columns=["race_id", "bet", "number", "payout"])


if __name__ == "__main__":
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    for name, t in zip(["race_results", "race_infos", "return_tables"], make()):
        t.to_parquet(out / f"{name}.parquet")
    print("架空データを data/processed に作りました")
