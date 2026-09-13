"""第二十八段の判定。compare_checkpoints.py の出力 (--no-verdict) を読み、
s28_预登记.md 第四節の規則を当てる。

【なぜ compare_checkpoints.py の判定文を使わないか】あちらの規則は第十七段のもので、
「p<0.01 かつ 差>=0.002 なら有効 / 上限<0.002 なら無効 / それ以外は検出力不足」。
**真ん中に死区がある** (第四十八章で廃止した形)。ここでは区間としきい値の
位置だけで三つに分ける。両側とも量で守る (問いが量だから)。

【数の取り方】McNemar 表の「B だけ正解」「A だけ正解」と精度表の件数から
差 = (b - c) / n、SE = sqrt(b + c) / n を計算し直す (compare_checkpoints.py と同じ式)。
**計算し直した差が表に印字された B-A と合わなければ落とす** ——
読み取る列を取り違えたとき、黙って別の数で判定しないため。

【取り違え防止】A が小さい池、B が大きい池であることを出力の見出しで確かめる。
逆に渡すと差の符号が反転し、「咬む」と「咬まない」が入れ替わる。

終了コード: 0 = 判定が出た / それ以外 = 検査そのものの失敗
"""

from __future__ import annotations

import argparse
import re
import sys
from math import sqrt

Z99 = 2.5758293
EFFECT = 0.002
LABELS = ("打牌", "応答", "立直")


def parse(text):
    if "【McNemar" not in text:
        raise SystemExit("★ McNemar 表が見当たらない。比較が途中で落ちたか、出力の形が変わった")
    acc_part, mc_part = text.split("【McNemar", 1)
    acc = {}
    for lab in LABELS:
        m = re.search(rf"^\s*{lab}\s+([\d,]+)\s+([\d.]+)\s+([\d.]+)\s+([+-][\d.]+)\s*$",
                      acc_part, re.M)
        if m:
            acc[lab] = (int(m.group(1).replace(",", "")), float(m.group(2)),
                        float(m.group(3)), float(m.group(4)))
    mc = {}
    for lab in LABELS:
        m = re.search(rf"^\s*{lab}\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([+-][\d.]+)\s+", mc_part, re.M)
        if m:
            b, c, nd = (int(m.group(i).replace(",", "")) for i in (1, 2, 3))
            if b + c != nd:
                raise SystemExit(f"★ {lab}: B だけ {b} + A だけ {c} が食違い計 {nd} と合わない")
            mc[lab] = (b, c, float(m.group(4)))
    if "打牌" not in acc or "打牌" not in mc:
        raise SystemExit("★ 打牌の行が読めない")
    return acc, mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="compare_checkpoints.py の出力")
    ap.add_argument("--ckpt-small", default="sl_baseline_frozen_s28_rep_small.pth")
    ap.add_argument("--ckpt-big", default="sl_baseline_frozen_s28_rep_big.pth")
    ap.add_argument("--passes-small", default="4.73")
    ap.add_argument("--passes-big", default="0.79")
    cli = ap.parse_args()

    with open(cli.log, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    if not re.search(rf"^\s*A = .*\({re.escape(cli.ckpt_small)}\)", text, re.M):
        raise SystemExit(f"★ A が {cli.ckpt_small} になっていない。A/B の取り違えを疑う")
    if not re.search(rf"^\s*B = .*\({re.escape(cli.ckpt_big)}\)", text, re.M):
        raise SystemExit(f"★ B が {cli.ckpt_big} になっていない。A/B の取り違えを疑う")

    acc, mc = parse(text)
    print(f"=== 第二十八段 重複率の探針 (B 大池 {cli.passes_big} 周 - A 小池 {cli.passes_small} 周) ===")
    print(f"  (配対 McNemar、100 万検証行。しきい値 {EFFECT})")
    verdict_line = None
    for lab in LABELS:
        if lab not in acc or lab not in mc:
            continue
        n, a, bacc, printed = acc[lab]
        b, c, printed_mc = mc[lab]
        diff = (b - c) / n
        se = sqrt(b + c) / n
        if abs(round(diff, 4) - printed_mc) > 0.00011 or abs(round(diff, 4) - printed) > 0.00011:
            raise SystemExit(f"★ {lab}: 計算し直した差 {diff:+.5f} が印字 {printed:+.4f} / "
                             f"{printed_mc:+.4f} と合わない。読み取る列を取り違えている")
        lo, hi = diff - Z99 * se, diff + Z99 * se
        tag = "(主)" if lab == "打牌" else "(描述)"
        print(f"  {lab} {tag}  n={n:,}  A {a:.4f} -> B {bacc:.4f}  "
              f"差 {diff:+.5f} ± {se:.5f}  99% [{lo:+.5f}, {hi:+.5f}]")
        if lab == "打牌":
            if lo > EFFECT:
                verdict_line = (f"判定: 下端 {lo:+.5f} > {EFFECT} -> **{cli.passes_small} 周で重複が咬む**。"
                                "data_v5 に実測の根拠がある (縮池で量が膨らんでいる可能性あり)")
            elif hi < EFFECT:
                verdict_line = (f"判定: 上端 {hi:+.5f} < {EFFECT} -> **{cli.passes_small} 周でも咬まない**。"
                                "算力を足すだけでよく、data_v5 は要らない")
            else:
                verdict_line = (f"判定: 区間が {EFFECT} を跨ぐ -> **未定**。"
                                "現状維持 (data_v5 は作らない) で並べて報告する")
    print()
    print("  " + verdict_line)
    print("  (立直の区間は広い。立直の列で結論を出さない)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
