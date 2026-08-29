"""劣化の強さ keep と、実際に得られる AUC の対応を先に測る。

【なぜ先に測るか 2026-08-30】
「AUC ≒ 0.5 + 0.5*keep になるはず」は紙の上の見積もりでしかない。
第八段では λ の量綱を紙で見積もって 1000 倍外し、危うく偽陰性を出すところだった。
対局を 1 本 67 分かけて回す前に、**ラベルだけで** 対応表を作る。
モデルの前向きすら要らないので数秒で終わる。

劣化は評価側と同じ手順で行う:各聴牌者について確率 1-keep で
待ちを同じ枚数の無関係な牌に移す。
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np

from danger_head_audit import auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v3/val_dataset.h5")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=970000)
    cli = ap.parse_args()

    with h5py.File(cli.data, "r") as f:
        total = f["target_danger"].shape[0]
        idx = np.linspace(0, total - 1, min(cli.n, total)).astype(np.int64)
        # h5py は昇順の添字しか受け付けない
        dt = f["target_danger"][np.sort(idx)].astype(np.float32)
    dt = dt.reshape(-1, 3, 34)
    n = dt.shape[0]
    print(f"{cli.data}: {n:,} 件を使う")

    true34 = dt.sum(1)
    y = (true34 > 0).reshape(-1)
    print(f"危険な牌枠の割合 {y.mean()*100:.3f}%")
    print()
    print("=" * 56)
    print(f"  {'keep':>6s} {'実測 AUC':>10s} {'紙の見積り':>10s} {'差':>8s}")
    print("=" * 56)

    for keep in (0.0, 0.2, 0.4, 0.54, 0.6, 0.8, 0.9, 1.0):
        rng = np.random.default_rng(cli.seed)
        deg = dt.copy()
        for i in range(n):
            for r in range(3):
                w = deg[i, r]
                if w.sum() > 0 and keep < 1.0 and rng.random() > keep:
                    k = int((w > 0).sum())
                    val = w[w > 0][0]          # 立直 1.0 / 非立直 0.6 を保つ
                    new = np.zeros(34, dtype=np.float32)
                    new[rng.choice(34, size=min(k, 34), replace=False)] = val
                    deg[i, r] = new
        a = auc(deg.sum(1).reshape(-1), y)
        est = 0.5 + 0.5 * keep
        print(f"  {keep:6.2f} {a:10.4f} {est:10.4f} {a-est:+8.4f}")

    print()
    print("  danger 頭の実力は聴牌局面で AUC 0.77 前後 (第三十三章)。")
    print("  それに相当する keep を、この表から読んで検算点に使う。")


if __name__ == "__main__":
    main()
