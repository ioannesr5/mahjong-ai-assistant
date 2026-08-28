"""同じ牌山で戦わせた 2 つの方策を、半荘ごとに突き合わせて比べる。

【なぜ必要か】
600 半荘の平均順位は、独立標本なら SE = 1.118/sqrt(600) = 0.0456。
今回の候補 (danger lambda=20) と基線の差は 0.047 でほぼ同じ大きさなので、
集計値を並べただけでは「効いた」とは言えない。

種を揃えてあるので配牌の運は共通。差だけを見れば配牌由来のばらつきが
相殺され、同じ半荘数でずっと細かい差が見える **はず** である。
ただし小さな logit の差でも打牌が変われば以降の局面は分岐するので、
相殺がどれだけ効くかは実測しないと分からない。相関 rho もここで出す。

【この道具を作った理由】2026-08-28。牌山固定の不具合で 21 回ぶんの評価が
無効になった直後であり、同じ轍を踏まないために「差が測定限界を超えたか」を
毎回明示することにした。
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import sys

import numpy as np


def load(path: str) -> dict[int, tuple[int, int]]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[int(row["seed"])] = (int(row["rank"]), int(row["net"]))
    return out


def two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def main() -> None:
    # ログにリダイレクトされると Windows の既定符号化 (cp932) になり
    # 日本語が落ちるので明示する。
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="dump_",
                    help="突き合わせる CSV の接頭辞。段ごとに分けるため")
    cli = ap.parse_args()
    pre = cli.prefix
    base_path = f"{pre}base.csv"
    if not os.path.exists(base_path):
        print(f"基準の {base_path} が無い。先に評価を走らせること。")
        return
    base = load(base_path)
    print(f"基準 {base_path}: {len(base)} 半荘  平均順位 "
          f"{np.mean([v[0] for v in base.values()]):.4f}")

    print()
    hdr = (f"{'変体':<12}{'平均順位':>9}{'対応差':>9}{'SD(差)':>8}"
           f"{'SE':>8}{'z':>7}{'p':>9}{'rho':>7}{'判定':>10}")
    print(hdr)
    print("-" * len(hdr.encode("utf-8").decode("utf-8")) * 1)

    for path in sorted(glob.glob(f"{pre}*.csv")):
        name = os.path.basename(path)[len(pre):-4]
        if name == "base":
            continue
        var = load(path)
        keys = sorted(set(base) & set(var))
        if not keys:
            print(f"{name:<12} 突き合わせできる種が無い (worker 数か半荘数が違う)")
            continue
        b = np.array([base[k][0] for k in keys], dtype=float)
        v = np.array([var[k][0] for k in keys], dtype=float)
        d = v - b                      # 正なら変体のほうが順位が悪い
        sd = float(d.std(ddof=1))
        se = sd / math.sqrt(len(d))
        z = float(d.mean() / se) if se > 0 else 0.0
        p = two_sided_p(z)
        rho = float(np.corrcoef(b, v)[0, 1]) if len(keys) > 2 else float("nan")
        verdict = "有意に改善" if (d.mean() < 0 and p < 0.05) else (
                  "有意に悪化" if (d.mean() > 0 and p < 0.05) else "判定不能")
        print(f"{name:<12}{v.mean():>9.4f}{d.mean():>9.4f}{sd:>8.3f}"
              f"{se:>8.4f}{z:>7.2f}{p:>9.4f}{rho:>7.3f}{verdict:>10}")

    # 差 0.05 を有意にするのに要る半荘数 (対応あり)。次の走行の設計に使う。
    print()
    for path in sorted(glob.glob(f"{pre}*.csv")):
        name = os.path.basename(path)[len(pre):-4]
        if name == "base":
            continue
        var = load(path)
        keys = sorted(set(base) & set(var))
        if len(keys) < 3:
            continue
        d = np.array([var[k][0] - base[k][0] for k in keys], dtype=float)
        sd = float(d.std(ddof=1))
        for target in (0.05, 0.03):
            n = (1.96 * sd / target) ** 2
            print(f"  {name}: 差 {target} を 5% 水準で拾うのに要る半荘数 ≈ {n:,.0f}")
        break   # SD は変体間でほぼ同じなので 1 つで足りる

    # 次段 (別の種で確かめ直す) のために、最良の lambda を書き出す。
    # 【なぜ別の種でやり直すか】lambda=20 は 12 個の比較の中から選ばれた。
    # 選んだのと同じ標本で検定すると、選択の分だけ有意になりやすい。
    # 選択に使っていない牌山で測り直さないと、改善したとは言えない。
    best, best_rank = None, float("inf")
    for path in sorted(glob.glob(f"{pre}dl*.csv")):
        name = os.path.basename(path)[len(pre):-4]
        var = load(path)
        r = float(np.mean([v[0] for v in var.values()]))
        if r < best_rank:
            best, best_rank = name[2:].lstrip("0") or "0", r
    if best is not None:
        with open("best_lambda.txt", "w", encoding="utf-8") as fh:
            fh.write(best)
        print(f"\n最良の lambda = {best} (平均順位 {best_rank:.4f}) を best_lambda.txt に書いた")


if __name__ == "__main__":
    main()
