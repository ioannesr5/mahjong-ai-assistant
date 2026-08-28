"""独立な 2 つの牌山 (confirm_ = 20260829, pool_ = 20260830) を併合して検定する。

【併合してよい理由】どちらの牌山も lambda=20 の選抜には使っていない。
選抜に使ったのは第一段/第二段の種 20260828 だけである。
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np


def load(p):
    with open(p, encoding="utf-8") as fh:
        return {int(r["seed"]): (int(r["rank"]), int(r["net"])) for r in csv.DictReader(fh)}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    blocks = [("confirm_", "20260829"), ("pool_", "20260830")]
    all_d = {0: [], 1: []}
    for pre, seed in blocks:
        bp, vp = f"{pre}base.csv", f"{pre}dl20.csv"
        if not (os.path.exists(bp) and os.path.exists(vp)):
            print(f"{pre}: ファイルが無い。飛ばす。")
            continue
        b, v = load(bp), load(vp)
        k = sorted(set(b) & set(v))
        print(f"\n=== 牌山 {seed}  {len(k)} 半荘 ===")
        for i, label in ((0, "平均順位"), (1, "点数差")):
            d = np.array([v[j][i] - b[j][i] for j in k], float)
            all_d[i].append(d)
            se = d.std(ddof=1) / math.sqrt(len(d))
            z = d.mean() / se
            print(f"  {label:<6} 対応差 {d.mean():>+10.4f}  SE {se:>9.4f}  "
                  f"z {z:>6.2f}  両側 p {math.erfc(abs(z)/math.sqrt(2)):.4f}")

    print(f"\n=== 併合 ===")
    for i, label in ((0, "平均順位"), (1, "点数差")):
        if not all_d[i]:
            continue
        d = np.concatenate(all_d[i])
        se = d.std(ddof=1) / math.sqrt(len(d))
        z = d.mean() / se
        p2 = math.erfc(abs(z) / math.sqrt(2))
        print(f"  {label:<6} n={len(d):>5}  対応差 {d.mean():>+10.4f}  SE {se:>9.4f}  "
              f"z {z:>6.2f}  両側 p {p2:.4f}  片側 p {p2/2:.4f}")


if __name__ == "__main__":
    main()
