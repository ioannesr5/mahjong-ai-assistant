"""確認段の判定。独立な 2 つの牌山を併合し、協議 (docs/评估协议.md) の 4 条件で判定する。

【なぜ道具にするか 2026-08-28】
判定を毎回その場で考えると、都合の良い読み方に流れる。
実際、片側 p を持ち出せば第三段だけで「有意」と言えてしまう場面があった。
条件を紙ではなくコードに固定し、PASS/FAIL を機械に言わせる。

4 条件 (すべて満たすこと):
  1. 併合の両側 p < 0.01
  2. 2 つの牌山で符号が一致 (片方の外れ値で作った有意を弾く)
  3. 併合の効果量 |Δ| >= 0.02 順位
  4. 向きが事前指定どおり (--expect)

しきい値が 0.05 でなく 0.01 な理由は協議の文書に書いた。要は
生涯で 10 回ほど確認をする見込みなので 0.05/10 ≈ 0.005、丸めて 0.01。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

P_MAX = 0.01
EFFECT_MIN = 0.02


def load(p):
    with open(p, encoding="utf-8") as fh:
        return {int(r["seed"]): (int(r["rank"]), int(r["net"])) for r in csv.DictReader(fh)}


def stats(d: np.ndarray) -> tuple[float, float, float, float]:
    se = d.std(ddof=1) / math.sqrt(len(d))
    z = d.mean() / se if se > 0 else 0.0
    return float(d.mean()), float(se), float(z), math.erfc(abs(z) / math.sqrt(2))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="confirm_,pool_",
                    help="確認に使った 2 つの牌山の接頭辞。カンマ区切り")
    ap.add_argument("--variant", default="dl20", help="比べる設定の名前 (CSV の接尾辞)")
    ap.add_argument("--base", default="base", help="基準の名前")
    ap.add_argument("--expect", choices=["better", "worse"], default="better",
                    help="事前に予告した向き。better = 順位が下がる (良くなる)")
    cli = ap.parse_args()

    blocks = [b for b in cli.blocks.split(",") if b]
    per_block, all_d = [], {0: [], 1: []}

    for pre in blocks:
        bp, vp = f"{pre}{cli.base}.csv", f"{pre}{cli.variant}.csv"
        if not (os.path.exists(bp) and os.path.exists(vp)):
            print(f"{pre}: ファイルが無い ({bp} / {vp})。中止。")
            sys.exit(1)
        b, v = load(bp), load(vp)
        k = sorted(set(b) & set(v))
        print(f"\n=== 牌山 {pre.rstrip('_')}  {len(k)} 半荘 ===")
        for i, label in ((0, "平均順位"), (1, "点数差")):
            d = np.array([v[j][i] - b[j][i] for j in k], float)
            all_d[i].append(d)
            m, se, z, p = stats(d)
            print(f"  {label:<6} 対応差 {m:>+10.4f}  SE {se:>9.4f}  z {z:>6.2f}  両側 p {p:.4f}")
            if i == 0:
                per_block.append(m)

    print("\n=== 併合 ===")
    verdict = {}
    for i, label in ((0, "平均順位"), (1, "点数差")):
        d = np.concatenate(all_d[i])
        m, se, z, p = stats(d)
        print(f"  {label:<6} n={len(d):>5}  対応差 {m:>+10.4f}  SE {se:>9.4f}  "
              f"z {z:>6.2f}  両側 p {p:.4f}")
        if i == 0:
            verdict = {"m": m, "p": p, "n": len(d)}

    # --- 協議による判定 ---
    want_neg = cli.expect == "better"
    c1 = verdict["p"] < P_MAX
    # 「2 つの牌山で符号が一致」。and/or の優先順位に頼らず明示的に書く。
    # 判定規則は読んで一意でなければならない。
    c2 = len(per_block) >= 2 and (
        all(x < 0 for x in per_block) or all(x > 0 for x in per_block)
    )
    c3 = abs(verdict["m"]) >= EFFECT_MIN
    c4 = (verdict["m"] < 0) == want_neg

    print(f"\n=== 協議 (docs/评估协议.md) による判定 ===")
    print(f"  1. 併合 両側 p < {P_MAX}          {verdict['p']:.4f}      {'○' if c1 else '×'}")
    print(f"  2. 2 牌山で符号が一致            {['%+.4f' % x for x in per_block]}  {'○' if c2 else '×'}")
    print(f"  3. 効果量 |Δ| >= {EFFECT_MIN}           {abs(verdict['m']):.4f}      {'○' if c3 else '×'}")
    print(f"  4. 向きが事前指定 ({cli.expect})     {verdict['m']:+.4f}     {'○' if c4 else '×'}")
    ok = c1 and c2 and c3 and c4
    print(f"\n  >>> {'確立' if ok else '確立せず'} <<<")
    if not ok:
        print("  4 条件を満たしていない。docs/评估协议.md の『已确立的改进』に足さないこと。")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
