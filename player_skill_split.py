"""強さ指数の値打ちを **分半** で正しく測る。

【なぜ分半でないと駄目か 2026-08-31】
player_skill_reliability.py は行動統計と平均順位を **同じ対局** から出し、
回帰したら相関 0.745 が出た。だがこれは信用できない。
和了率が高い半荘は順位も良い ——「同じ運」が両方を押し上げているからで、
ほとんど同義反復である。

その証拠が出ていた: **予測順位の SD 0.0545 > 真の順位の SD 0.0338**。
真の値の予測量が、真の値より大きくばらつくことはあり得ない。
超えているのは、予測量が雑音まで拾っているから。

そこで打者ごとに対局を 2 つに割り、
  A 半分から  -> 行動統計 (放銃率 / 和了率 / 立直率 / 副露率)
  B 半分から  -> 平均順位
を作って突き合わせる。運は半分ごとに独立なので、この相関は
**行動統計が本当に腕を捉えているぶんだけ** を表す。

さらに B 半分の観測順位にも雑音が乗っているので、
減衰補正 (信頼性の平方根で割る) をして「真の腕との相関」を出す。
これが条件付けで使える信号の上限になる。
"""

from __future__ import annotations

import glob
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from player_skill_reliability import scan


def scan_indexed(arg):
    i, path = arg
    return i, scan(path)


def main() -> None:
    files = sorted(glob.glob("data/logs/**/*.mjson", recursive=True))
    print(f"牌譜 {len(files):,} 個を走査して、打者ごとに 2 つに割る")
    # 半分の割り方は牌譜の通し番号の偶奇。打者にも時期にも依らないので偏らない。
    half = [defaultdict(lambda: np.zeros(7)), defaultdict(lambda: np.zeros(7))]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, rows in ex.map(scan_indexed, enumerate(files), chunksize=128):
            h = half[i & 1]
            for name, kyoku, di, ho, re, ca, rk in rows:
                a = h[name]
                a[0] += 1; a[1] += kyoku; a[2] += di
                a[3] += ho; a[4] += re; a[5] += ca; a[6] += rk
            if i % 40000 == 0 and i:
                print(f"  {i:,}/{len(files):,}", flush=True)

    common = sorted(set(half[0]) & set(half[1]))
    A = np.array([half[0][k] for k in common])
    B = np.array([half[1][k] for k in common])
    print(f"両方の半分に現れる打者 {len(common):,} 人")

    for min_seat in (50, 100, 200):
        # 各半分でこれだけの席がある打者だけ見る (合計では 2 倍)
        m = (A[:, 0] >= min_seat) & (B[:, 0] >= min_seat)
        if m.sum() < 50:
            continue
        a, b = A[m], B[m]
        print()
        print("=" * 78)
        print(f"【各半分に {min_seat} 席以上ある打者 {m.sum():,} 人】")
        print("=" * 78)

        stats_a = np.column_stack([a[:, 2] / a[:, 1], a[:, 3] / a[:, 1],
                                   a[:, 4] / a[:, 1], a[:, 5] / a[:, 1]])
        stats_b = np.column_stack([b[:, 2] / b[:, 1], b[:, 3] / b[:, 1],
                                   b[:, 4] / b[:, 1], b[:, 5] / b[:, 1]])
        rank_a, rank_b = a[:, 6] / a[:, 0], b[:, 6] / b[:, 0]

        print("  行動統計そのものの半分間の相関 (再現するか = 本当に個人の癖か)")
        for j, label in enumerate(("放銃率", "和了率", "立直率", "副露率")):
            r = float(np.corrcoef(stats_a[:, j], stats_b[:, j])[0, 1])
            print(f"    {label:8s} {r:6.3f}")
        r_rank = float(np.corrcoef(rank_a, rank_b)[0, 1])
        print(f"    {'平均順位':8s} {r_rank:6.3f}   <- これが順位の信頼性そのもの")

        # A の統計 -> B の順位。運が独立なので同義反復にならない。
        w = np.minimum(a[:, 0], b[:, 0])
        X = np.column_stack([stats_a, np.ones(len(stats_a))])
        Xw = X * np.sqrt(w)[:, None]
        beta, *_ = np.linalg.lstsq(Xw, rank_b * np.sqrt(w), rcond=None)
        pred = X @ beta
        r_cross = float(np.corrcoef(pred, rank_b)[0, 1])
        print()
        print(f"  A 半分の行動統計 -> B 半分の順位: 相関 {r_cross:.3f}")
        print(f"    係数 放銃 {beta[0]:+.3f} / 和了 {beta[1]:+.3f} / "
              f"立直 {beta[2]:+.3f} / 副露 {beta[3]:+.3f}")
        if r_rank > 0:
            # B の順位にも雑音が乗っている。減衰補正で「真の腕との相関」に直す。
            r_true = min(r_cross / np.sqrt(r_rank), 1.0)
            print(f"    減衰補正して **真の腕との相関 {r_true:.3f}**")
            # 真の腕の SD (順位の単位) x その相関 = 条件で動かせる幅
            mu = float(np.average(rank_b, weights=w))
            obs = float(np.average((rank_b - mu) ** 2, weights=w))
            noise = float(np.average(1.25 / b[:, 0], weights=w))
            sd_true = np.sqrt(max(obs - noise, 0.0))
            print(f"    真の腕の SD {sd_true:.4f} 順位")
            print(f"    指数で掴めるのは SD {sd_true*r_true:.4f} ぶん")
            print(f"    -> 平均から上位 10% (+1.28 SD) に条件付けたときの理論上の幅: "
                  f"{1.28*sd_true*r_true:.4f} 順位")


if __name__ == "__main__":
    main()
