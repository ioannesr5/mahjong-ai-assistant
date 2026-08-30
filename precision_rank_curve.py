"""第十二段の解析: **precision@1 で順位が説明できるか** を確かめる。

【何を確かめるのか 2026-08-30】
第十段 (keep 0.8/0.9/0.95/1.0) は precision 0.81〜1.00 しか見ておらず、
本物の danger 頭 (precision@1 = 0.1692) は **その区間の外**にあった。
第三十九章で「4 点の曲線を本物の頭に外挿しても意味が無い」と書いた。
第十二段 (keep 0.2/0.35/0.5) で 0.24〜0.53 を埋めたので、
**外挿ではなく内挿で** 本物の頭の位置を当てられるようになった。

当たれば precision@1 は順位の十分統計量の候補になり、
**対局を回さずに (val の h5 だけで) 頭の改良を選別できる**。
外れれば precision も違うということで、第三十八章はもう一度書き直しになる。

種は全部 20261001、λ=4、2,400 半荘、同じ牌山。基準も同じ。
劣化オラクルの precision は解析式
    precision@1 = keep * 1.0 + (1 - keep) * (待ち平均 / 34)
で、待ち平均 1.72 枚は precision_probe.py の実測。
念のためモンテカルロでも確かめる。
"""

from __future__ import annotations

import numpy as np

WAITS_MEAN = 1.72          # precision_probe.py の実測 (聴牌している家の待ち枚数)
HEAD_PREC = 0.1692         # 本物の danger 頭の precision@1 (precision_probe.py)
HEAD_RANK = -0.0171        # 本物の頭 λ=4 の対応差 (第九段 orc_pred4)
BASE = "deg_base.csv"

POINTS = [
    # keep,  csv,            どの段で測ったか
    (0.20, "deg_k20.csv", "第十二段"),
    (0.35, "deg_k35.csv", "第十二段"),
    (0.50, "deg_k50.csv", "第十二段"),
    (0.80, "deg_k80.csv", "第十段"),
    (0.90, "deg_k90.csv", "第十段"),
    (0.95, "deg_k95.csv", "第十段"),
    (1.00, "deg_k100.csv", "第十段"),
]


def load(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    return a["seed"].astype(np.int64), a["rank"].astype(np.float64)


def paired(a_csv, b_csv):
    """a - b の対応差。seed で突き合わせる (順序に依存しない)。"""
    sa, ra = load(a_csv)
    sb, rb = load(b_csv)
    oa, ob = np.argsort(sa, kind="stable"), np.argsort(sb, kind="stable")
    sa, ra, sb, rb = sa[oa], ra[oa], sb[ob], rb[ob]
    if not np.array_equal(sa, sb):
        raise SystemExit(f"★ 種が一致しない: {a_csv} vs {b_csv}")
    d = ra - rb
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


def mc_precision(keep, n=400_000, seed=7):
    """劣化オラクルの precision@1 をモンテカルロで確かめる。
    待ち枚数は平均 1.72 のポアソン (>=1) で近似する。解析式との一致だけ見る。"""
    rng = np.random.default_rng(seed)
    k = rng.poisson(WAITS_MEAN - 1, size=n) + 1
    keep_mask = rng.random(n) < keep
    # 保持: top1 は必ず真の待ち。差し替え: 34 枚から k 枚を無作為に選び直す
    hit = np.where(keep_mask, 1.0, k / 34.0)
    return float(hit.mean())


def main() -> None:
    base_prec = WAITS_MEAN / 34.0
    rows = []
    for keep, csv, stage in POINTS:
        prec = keep + (1 - keep) * base_prec
        d, se, n = paired(csv, BASE)
        rows.append((keep, prec, d, se, n, stage))

    print("=" * 82)
    print("【1】precision@1 -> 順位 (全 8 点、種 20261001、λ=4、2,400 半荘)")
    print("=" * 82)
    print(f"  {'keep':>6s} {'precision':>10s} {'対応差':>9s} {'SE':>7s} {'出典':>10s}")
    print(f"  {'(本物)':>6s} {HEAD_PREC:10.4f} {HEAD_RANK:9.4f} {0.0139:7.4f} {'第九段':>10s}  <- 頭")
    for keep, prec, d, se, n, stage in rows:
        print(f"  {keep:6.2f} {prec:10.4f} {d:9.4f} {se:7.4f} {stage:>10s}")

    print()
    print("  解析式とモンテカルロの照合:")
    for keep, *_ in POINTS[:3]:
        an = keep + (1 - keep) * base_prec
        print(f"    keep={keep:.2f}  解析 {an:.4f}  MC {mc_precision(keep):.4f}")

    print()
    print("=" * 82)
    print("【2】区間ごとの傾き (順位 / precision 1 単位)")
    print("=" * 82)
    for i in range(len(rows) - 1):
        p0, p1 = rows[i][1], rows[i + 1][1]
        r0, r1 = rows[i][2], rows[i + 1][2]
        print(f"  {p0:.3f} -> {p1:.3f}   Δ順位 {r1-r0:+.4f}   傾き {(r1-r0)/(p1-p0):+.3f}")

    print()
    print("=" * 82)
    print("【3】現実区間 (第十二段の 3 点) で直線を引き、本物の頭の位置を当てる")
    print("=" * 82)
    p = np.array([r[1] for r in rows[:3]])
    r = np.array([r[2] for r in rows[:3]])
    slope, icpt = np.polyfit(p, r, 1)
    pred = slope * HEAD_PREC + icpt
    # 予測の不確かさ: 3 点の SE を伝播させる代わりに、点ごとに揺らして再フィット
    ses = np.array([x[3] for x in rows[:3]])
    rng = np.random.default_rng(11)
    boot = []
    for _ in range(20000):
        rr = r + rng.normal(0, ses)
        s, c = np.polyfit(p, rr, 1)
        boot.append(s * HEAD_PREC + c)
    boot = np.array(boot)
    print(f"  直線: 順位 = {slope:+.4f} x precision {icpt:+.4f}")
    print(f"  precision {HEAD_PREC:.4f} での予測 : {pred:+.4f}  (±{boot.std():.4f})")
    print(f"  本物の頭の実測              : {HEAD_RANK:+.4f}  (±0.0139)")
    diff = HEAD_RANK - pred
    dse = float(np.hypot(boot.std(), 0.0139))
    print(f"  差 {diff:+.4f}   合成 SE {dse:.4f}   z = {diff/dse:+.2f}")
    print()
    if abs(diff / dse) < 2:
        print("  -> 矛盾しない。precision@1 は順位の十分統計量の候補として残る。")
    else:
        print("  -> 食い違う。precision@1 だけでは順位は決まらない。")

    print()
    print("=" * 82)
    print("【4】precision を上げたら順位はいくら買えるか (現実区間の傾きで)")
    print("=" * 82)
    print(f"  {'precision':>10s} {'予測順位':>10s} {'今 (0.169) からの上積み':>24s} {'打牌精度に換算':>16s}")
    for target in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        v = slope * target + icpt
        gain = v - HEAD_RANK
        print(f"  {target:10.2f} {v:10.4f} {gain:24.4f} {gain/-0.014*0.001:16.4f}")
    print()
    print("  換算は第二十二章: 打牌精度 +0.001 ≒ 平均順位 -0.014")


if __name__ == "__main__":
    main()
