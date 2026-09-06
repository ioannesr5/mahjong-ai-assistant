"""対応のある評価の中身を分解して描く。**主指標の代わりではない。**

平均順位は paired_rank_test.py が出す。こちらはその平均が
どこから来ているかを見るための付帯記述で、
「平均順位が思わしくないから別の指標で言い直す」ために使ってはいけない
(s19_預登記.md 第五節)。

見るもの:
  1. 順位ごとの占有率 (1 位率 / 2 位率 / 3 位率 / 4 位率) と対の差。
     天鳳の安定段位は 1 位率と 4 位率に強く効くので、平均順位が同じでも
     中身が違うことがある。
  2. **食い違い率** —— 同じ牌山で両者の順位が違った割合。
     貪欲手番なので序盤は同じ手を打つことが多く、分岐しなければ
     順位は完全に一致する。一致した半荘は差に一切寄与しないので、
     実効的な標本はここで決まる。SD(差) がなぜその値なのかは
     この率でほぼ説明がつく。
  3. 収支の分布 (箱ひげの代わりに分位点)。平均は飛びに引きずられる。
"""

from __future__ import annotations

import argparse
import math

from paired_rank_test import load


def quantiles(xs, qs=(0.05, 0.25, 0.50, 0.75, 0.95)):
    s = sorted(xs)
    n = len(s)
    out = []
    for q in qs:
        if n == 1:
            out.append(s[0])
            continue
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        out.append(s[lo] + (s[hi] - s[lo]) * (pos - lo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("var")
    ap.add_argument("--label-base", default="base")
    ap.add_argument("--label-var", default="var")
    args = ap.parse_args()

    b, v = load(args.base), load(args.var)
    if set(b) != set(v):
        raise SystemExit("★ 種の集合が違う。paired_rank_test.py と同じ理由で拒む")
    seeds = sorted(b)
    n = len(seeds)

    print(f"付帯記述  n = {n:,} 半荘   (主指標は paired_rank_test.py の平均順位)")
    print()

    # --- 1. 順位ごとの占有率 -------------------------------------------------
    print("  順位ごとの占有率")
    print(f"    {'':>6}  {args.label_base:>9}  {args.label_var:>9}  {'差':>9}  {'z':>7}")
    for r in (1, 2, 3, 4):
        ib = [1.0 if b[s][0] == r else 0.0 for s in seeds]
        iv = [1.0 if v[s][0] == r else 0.0 for s in seeds]
        pb, pv = sum(ib) / n, sum(iv) / n
        d = [x - y for x, y in zip(iv, ib)]
        dm = sum(d) / n
        if n > 1:
            sd = math.sqrt(sum((x - dm) ** 2 for x in d) / (n - 1))
            se = sd / math.sqrt(n)
        else:
            se = float("nan")
        z = dm / se if se and se == se and se > 0 else float("nan")
        print(f"    {r} 位  {pb:9.4f}  {pv:9.4f}  {dm:+9.4f}  {z:+7.2f}")
    print()

    # --- 2. 食い違い率 -------------------------------------------------------
    diff_rows = sum(1 for s in seeds if b[s][0] != v[s][0])
    same_rows = n - diff_rows
    print(f"  食い違い率  {diff_rows:,} / {n:,} = {diff_rows / n:.4f}")
    print(f"    順位が完全に一致した半荘 {same_rows:,} 件は差に寄与しない。")
    print("    貪欲手番なので分岐しなければ牌の流れごと同じになる。")
    if diff_rows:
        dd = [v[s][0] - b[s][0] for s in seeds if b[s][0] != v[s][0]]
        m = sum(dd) / len(dd)
        print(f"    食い違った半荘だけの平均差 {m:+.4f} "
              f"(全体の平均差 = これ x {diff_rows / n:.4f})")
    print()

    # --- 3. 収支の分位点 -----------------------------------------------------
    print("  収支の分位点 (平均は飛びに引きずられるので分位点も見る)")
    print(f"    {'':>6}  {'5%':>8} {'25%':>8} {'50%':>8} {'75%':>8} {'95%':>8}")
    for lab, d in ((args.label_base, b), (args.label_var, v)):
        qs = quantiles([d[s][1] for s in seeds])
        print(f"    {lab:>6}  " + " ".join(f"{q:8.0f}" for q in qs))
    print()
    print("  ※ ここは付帯記述。平均順位の結論を置き換えるものではない。")


if __name__ == "__main__":
    main()
