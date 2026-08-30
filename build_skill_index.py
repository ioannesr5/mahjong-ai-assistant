"""打者ごとの「強さ指数」を作って保存する (第二十九章 第 4 項の **データ側だけ**)。

【なぜ作るのに使わないのか 2026-08-31 / 第四十三章】
実測した収益の上限は 0.024 順位しかなく、しかも指数の最大の軸である立直率は
第六段が既に測っていて全局的には ≤0.02 しか残っていない。
0.024 を協議どおり確認するには半荘数を 4 倍にする必要があり、
**期待収益と測定雑音が同じ桁**になる。だから条件付けは投じない。

ただし h5 は第 3 項のためにどのみち再構築する。列を 1 つ増やす限界費用は
ほぼ 0 なので、**書くだけ書いておく**。そうすれば
「必要になったら旗 1 つで試せる」状態になり、
「今決めないと二度と足せない」という性質が消える。

【指数の作り方】
  1. 全牌譜から打者ごとに 局数 / 放銃 / 和了 / 立直 / 副露 / 順位和 を集計
  2. **分半** (A 半分の行動統計 -> B 半分の順位) で回帰係数を得る。
     同源で回帰すると同じ運が両方を押し上げ、和了率の係数が 8 倍に膨らむ
     (第四十三章で実測: -4.171 対 -0.525)
  3. その係数を全標本の統計に当てて「予測順位」を出す
  4. 標本数による縮小: index * n/(n+k)。席数の少ない打者は自動的に平均に寄る
  5. 席数で重み付けした z 得点に標準化して保存

【値の向き】予測順位が小さいほど強いので、**符号を反転** して
「大きいほど強い」に揃える。推論で「最強」を指定するときに直感的なため。
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from player_skill_reliability import scan

# 縮小の強さ。1 席 ≒ 8 局。第四十三章の実測では平均順位の信頼性が
# 席数 100 で 31%、200 で 28% 程度だった。行動統計はそれより遥かに安定だが、
# 席数 50 未満の打者は指数もぶれるので、そのあたりで半分に縮む値にする。
SHRINK_K = 50.0


def scan_indexed(arg):
    i, path = arg
    return i, scan(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="player_skill_index.json")
    ap.add_argument("--workers", type=int, default=8)
    cli = ap.parse_args()

    files = sorted(glob.glob("data/logs/**/*.mjson", recursive=True))
    print(f"牌譜 {len(files):,} 個を走査する")
    half = [defaultdict(lambda: np.zeros(7)), defaultdict(lambda: np.zeros(7))]
    with ProcessPoolExecutor(max_workers=cli.workers) as ex:
        for i, rows in ex.map(scan_indexed, enumerate(files), chunksize=128):
            h = half[i & 1]
            for name, kyoku, di, ho, re, ca, rk in rows:
                a = h[name]
                a[0] += 1; a[1] += kyoku; a[2] += di
                a[3] += ho; a[4] += re; a[5] += ca; a[6] += rk
            if i % 100000 == 0 and i:
                print(f"  {i:,}/{len(files):,}", flush=True)

    names = sorted(set(half[0]) | set(half[1]))
    tot = {n: half[0][n] + half[1][n] for n in names}

    # --- 係数は分半で得る (同源の回帰は共有された運を信号と数える) ---
    common = [n for n in names if half[0][n][0] >= 50 and half[1][n][0] >= 50]
    A = np.array([half[0][n] for n in common])
    B = np.array([half[1][n] for n in common])
    stats_a = np.column_stack([A[:, 2] / A[:, 1], A[:, 3] / A[:, 1],
                               A[:, 4] / A[:, 1], A[:, 5] / A[:, 1]])
    rank_b = B[:, 6] / B[:, 0]
    w = np.minimum(A[:, 0], B[:, 0])
    X = np.column_stack([stats_a, np.ones(len(stats_a))])
    beta, *_ = np.linalg.lstsq(X * np.sqrt(w)[:, None], rank_b * np.sqrt(w), rcond=None)
    pred_b = X @ beta
    r_cross = float(np.corrcoef(pred_b, rank_b)[0, 1])
    print(f"\n分半で係数を推定した打者 {len(common):,} 人 / 交差相関 {r_cross:.3f}")
    print(f"  係数 放銃 {beta[0]:+.3f} / 和了 {beta[1]:+.3f} / "
          f"立直 {beta[2]:+.3f} / 副露 {beta[3]:+.3f} / 定数 {beta[4]:+.3f}")

    # --- 全標本に当てる ---
    out_names, raw, seats = [], [], []
    for n in names:
        a = tot[n]
        if a[0] < 1 or a[1] < 1:
            continue
        x = np.array([a[2] / a[1], a[3] / a[1], a[4] / a[1], a[5] / a[1], 1.0])
        out_names.append(n)
        raw.append(float(x @ beta))
        seats.append(float(a[0]))
    raw = np.array(raw)
    seats = np.array(seats)

    # 予測順位は小さいほど強い -> 符号を反転して「大きいほど強い」に
    strength = -raw
    mu = float(np.average(strength, weights=seats))
    sd = float(np.sqrt(np.average((strength - mu) ** 2, weights=seats)))
    z = (strength - mu) / max(sd, 1e-9)
    # 標本数による縮小。席数が少ない打者は自動的に平均 (0) に寄る
    z_shrunk = z * (seats / (seats + SHRINK_K))

    print(f"\n打者 {len(out_names):,} 人 / 延べ {seats.sum():,.0f} 席")
    print(f"  縮小前の z: SD {z.std():.3f} / 縮小後: SD {z_shrunk.std():.3f}")
    for q in (1, 10, 50, 90, 99):
        print(f"  {q:2d}% 分位 {np.percentile(z_shrunk, q):+.3f}")
    order = np.argsort(-z_shrunk)
    print("\n  指数が高い 5 人 (席数つき):")
    for i in order[:5]:
        print(f"    {out_names[i][:20]:20s} {z_shrunk[i]:+.3f} ({int(seats[i]):,} 席)")
    print("  指数が低い 5 人:")
    for i in order[-5:]:
        print(f"    {out_names[i][:20]:20s} {z_shrunk[i]:+.3f} ({int(seats[i]):,} 席)")

    payload = {
        "beta": beta.tolist(),
        "r_cross": r_cross,
        "shrink_k": SHRINK_K,
        "note": "大きいほど強い。席数で縮小済み。第四十三章により学習では使わない",
        "index": {n: [round(float(zz), 4), int(s)]
                  for n, zz, s in zip(out_names, z_shrunk, seats)},
    }
    with open(cli.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    print(f"\n{cli.out} に保存した")


if __name__ == "__main__":
    main()
