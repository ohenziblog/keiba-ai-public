"""基準モデル。学習 -2021 / 調整 2022 / 検証 2023-2024/6。検証期間は選択に一切使わない。"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from keiba.features import build_features

P = Path("data/processed")


def softmax(s: np.ndarray, race: np.ndarray) -> np.ndarray:
    e = pd.Series(np.exp(s - s.max()))
    return (e / e.groupby(race).transform("sum")).to_numpy()


def race_logloss(p: np.ndarray, win: np.ndarray, races: int) -> float:
    return float(-np.log(np.clip(p[win == 1], 1e-9, 1)).sum() / races)


def roi(d: pd.DataFrame, mask: np.ndarray, seed: int = 0) -> str:
    b = d[mask]
    if b.empty:
        return "該当なし"
    day = b.groupby("date")["ret"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    s = day[rng.integers(0, len(day), (2000, len(day)))].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return f"点数 {len(b):6d} 的中 {b['win'].mean():.1%} 回収率 {b['ret'].mean():.1%} (95%区間 {lo:.1%}-{hi:.1%})"


def main() -> None:
    d, cols = build_features(pd.read_parquet(P / "race_results.parquet"), pd.read_parquet(P / "race_infos.parquet"))
    pay = pd.read_parquet(P / "return_tables.parquet").query("bet == 'win'")
    d = d.merge(pay[["race_id", "number", "payout"]], on=["race_id", "number"], how="left")
    d["ret"] = d["payout"].fillna(0) / 100
    y = d["date"].dt.year
    tr, va, te = d[y.between(2008, 2021)], d[y == 2022], d[y >= 2023]
    model = lgb.train(
        {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 300,
         "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": 0,
         "num_threads": 4},
        lgb.Dataset(tr[cols], tr["win"]), 1500, valid_sets=[lgb.Dataset(va[cols], va["win"])],
        callbacks=[lgb.early_stopping(50, verbose=False)])

    def parts(x: pd.DataFrame):
        return model.predict(x[cols], raw_score=True), -np.log(x["odds"].to_numpy()), x["race_id"].to_numpy(), x["win"].to_numpy()

    m, o, r, w = parts(va)
    n = va["race_id"].nunique()
    fit = lambda f, x0: minimize(f, x0, method="Nelder-Mead").x
    a = fit(lambda c: race_logloss(softmax(c[0] * m, r), w, n), [1.0])
    k = fit(lambda c: race_logloss(softmax(c[0] * o, r), w, n), [1.0])
    c = fit(lambda c: race_logloss(softmax(c[0] * m + c[1] * o, r), w, n), [0.3, 0.8])
    m, o, r, w = parts(te)
    n = te["race_id"].nunique()
    P_ = {"モデルのみ": softmax(a[0] * m, r), "市場 (確定オッズ)": softmax(k[0] * o, r), "モデル+市場": softmax(c[0] * m + c[1] * o, r)}
    print(f"木の数 {model.best_iteration} / 検証 {n} レース {len(te)} 頭 / 混合の重み モデル {c[0]:.3f} 市場 {c[1]:.3f}")
    for name, p in P_.items():
        s = pd.Series(p, index=te.index)
        top = (s == s.groupby(te["race_id"]).transform("max")).to_numpy()
        print(f"[{name}] 対数損失 {race_logloss(p, w, n):.4f} | 1位を単勝: {roi(te, top)}")
    for name in ["モデルのみ", "モデル+市場"]:
        ev = P_[name] * te["odds"].to_numpy()
        for th in [1.0, 1.1, 1.2]:
            print(f"[{name}] 期待値 {th} 超を単勝: {roi(te, ev > th)}")
    imp = pd.Series(model.feature_importance("gain"), cols).sort_values(ascending=False)
    print("効いた特徴:", ", ".join(imp.index[:10]))


if __name__ == "__main__":
    main()
