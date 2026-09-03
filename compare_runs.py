"""v3 と v4 の学習曲線を、同じ step で並べる。

【なぜログではなく CSV を読むか 2026-09-04】
これまでは s18_v4.log の進捗行を正規表現で拾っていた。だが 2026-09-04、
別の会話が PATH の壊れた環境から見張りを起こし、その見張りが
stage18_retrain.sh を再開させた。そこで mv が command not found で落ち、
直後の `> s18_v4.log` が **18.8 MB の記録を 0 バイトにした**。

sl_history_v4.csv は各検証で追記されるだけなので無事だった。しかも
v3 の sl_history.csv と列が同じ。**同じ形の、消えにくい方を読む。**

なお両者は損失関数が違う (v4 は価値 4-way + 補助頭 2 つ) ので、
val_loss は比べられない。比べてよいのは精度の列だけ。

usage: python compare_runs.py [窓の幅]
"""

from __future__ import annotations

import csv
import statistics as st
import sys

V3, V4 = "sl_history.csv", "sl_history_v4.csv"
COLS = ("acc_discard", "acc_response", "acc_riichi")
LABEL = {"acc_discard": "打牌", "acc_response": "応答", "acc_riichi": "立直"}
# 検証 60,000 件のうち各決定が占める割合から出した概算の SE。
# 単点の揺れをこれ以上の意味に読まないための目安。
SE = {"acc_discard": 0.0017, "acc_response": 0.0031, "acc_riichi": 0.0088}


def load(path: str) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[int(r["step"])] = {c: float(r[c]) for c in COLS}
    return out


def main() -> None:
    a, b = load(V3), load(V4)
    common = sorted(set(a) & set(b))
    if not common:
        raise SystemExit("共通の step が無い")
    last = max(common)
    print(f"  v3 {len(a):,} 点 / v4 {len(b):,} 点 / 共通 {len(common):,} 点")
    print(f"  v4 の到達点 step {last:,} / 413,054 ({last/413054:.1%})\n")

    print(f"  {'step':>8s} | " + " | ".join(
        f"{'v3 '+LABEL[c]:>8s} {'v4 '+LABEL[c]:>8s} {'差':>8s}" for c in COLS))
    marks = [s for s in common if s % 40000 == 0] + [last]
    for s in sorted(set(marks)):
        cells = " | ".join(f"{a[s][c]:8.4f} {b[s][c]:8.4f} {b[s][c]-a[s][c]:+8.4f}"
                           for c in COLS)
        print(f"  {s:8,} | {cells}")

    width = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    print(f"\n  直近 {width:,} 歩の平均差 (単点の SE も併記。窓平均は独立標本ではないので"
          "\n  誤差棒の代わりにはならない — 最終判定は走了後の対検定で):")
    win = [s for s in common if s > last - width]
    for c in COLS:
        d = [b[s][c] - a[s][c] for s in win]
        if len(d) > 1:
            print(f"    {LABEL[c]:4s} {st.mean(d):+.4f}   (単点の SE ≒ {SE[c]:.4f}, {len(d)} 点)")

    print("\n  v3 の最終 (step 411,000): 打牌 0.7674 / 応答 0.9368 / 立直 0.8295")
    print(f"  v4 の現在 (step {last:,}): "
          + " / ".join(f"{LABEL[c]} {b[last][c]:.4f}" for c in COLS))
    print("\n  注意: val_loss は損失関数が違うので比較しない (v4 は価値 4-way + 補助頭 2 つ)。")


if __name__ == "__main__":
    main()
