"""第十六段の試走 3 本を並べる。

【換算について】以前の版はここで「打牌 +0.001 ≒ 順位 -0.014」を掛けて
順位に換算していた。第四十四章でこの係数は **停止** した:
出所の 3 点は誤差棒が無く、区間ごとの傾きが 11 倍違う。
第十四段の直接測定は -0.0023 ± 0.0080 で、公表値と 4〜6 倍ずれる。
そもそも「精度 -> 順位」の換算率は **どの決定が変わったか** に依存するので、
単一の定数は存在しない。だからここでは換算しない。精度は精度のまま出す。
"""

from __future__ import annotations

import json
import os

TAGS = ("base", "full", "spat")


def main() -> None:
    rows = []
    for tag in TAGS:
        p = f"sl_metrics_v3_{tag}.json"
        done = os.path.exists(f"s16_done_{tag}.txt")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("_placeholder"):
            continue
        rows.append((tag, done, m))
    if not rows:
        raise SystemExit("結果が無い")

    print(f"  {'構成':6s} {'済':2s} {'step':>8s} {'val_loss':>9s} "
          f"{'打牌':>8s} {'応答':>8s} {'立直':>8s} {'top3':>8s}")
    for tag, done, m in rows:
        print(f"  {tag:6s} {'○' if done else '×':2s} {m.get('step', 0):8,} "
              f"{m.get('val_loss', 0):9.4f} {m.get('acc_discard', 0):8.4f} "
              f"{m.get('acc_response', 0):8.4f} {m.get('acc_riichi', 0):8.4f} "
              f"{m.get('top3', 0):8.4f}")

    d = {t: m for t, _, m in rows}
    steps = {t: m.get("step", 0) for t, _, m in rows}
    if len(set(steps.values())) > 1:
        print(f"\n  ★ ステップ数が揃っていない {steps} -> 直接比較できない")

    print()
    if "base" in d and "full" in d:
        print(f"  full - base = {d['full']['acc_discard'] - d['base']['acc_discard']:+.4f} "
              f"(打牌精度。ラベルと頭の変更ぜんぶ)")
    if "full" in d and "spat" in d:
        print(f"  full - spat = {d['full']['acc_discard'] - d['spat']['acc_discard']:+.4f} "
              f"(空間ヘッドの寄与だけ)")

    print("\n  読み方: 400 万サンプルは収束前。同じ予算での相対比較にのみ使う。")
    print("  ここで見るのは『明らかに壊れた構成を落とす』ことであって、最良を決めることではない。")
    print("  順位への換算はしない (第四十四章で換算係数を停止した)。")


if __name__ == "__main__":
    main()
