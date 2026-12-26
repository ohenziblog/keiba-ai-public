# 競馬予想AIの作り方（公開版）

競馬予想AIを、**未来の情報を混ぜずに**作って検証するためのサンプルコードです。

- データは入っていません。動作確認には、乱数で作る架空データを使います。
- 実際のレースデータと、データを集めるプログラムは公開していません。
- 馬券の購入をすすめるものではなく、利益も保証しません。

## 動かし方

```bash
uv sync
PYTHONPATH=src uv run python -m keiba.sample_data   # 架空データを作る
PYTHONPATH=src uv run python -m keiba.baseline      # 学習と検証
uv run pytest
```

## 考え方

1. 過去の集計は「前日まで」。同じ日の別レースの結果も使わない（`features.py`）
2. 学ぶ期間・選ぶ期間・採点する期間を、時間順に分ける（`baseline.py`）
3. オッズから計算した確率と比べて、本当に良くなったかを見る
4. 未来の結果を書き換えても特徴量が変わらないことを、自動テストで確かめる（`tests/`）
5. 同じ考え方を Lean 4 でも証明する（`proofs/NoLeak.lean`）

`rating.py` は、対戦相手の強さを加味した実力の点数（Elo を多頭立てに広げたもの）です。

## ライセンス

MIT License（`LICENSE`）
