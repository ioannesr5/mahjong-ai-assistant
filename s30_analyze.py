"""第三十段の判定。compare_checkpoints.py の出力 3 本を読み、s30_预登记.md 第三節の規則を当てる。

  python s30_analyze.py AB.log ApB.log AAp.log

【取り違え防止】各ログの A = / B = の行が予定のチェックポイントであることを確かめる。
逆だと差の符号が反転し、採用と不採用が入れ替わる。
差と SE は McNemar 表から計算し直し、印字された B-A と合わなければ落とす (s28_analyze.py と同じ)。

出力の最後の行は必ず `VERDICT: ADOPT` / `VERDICT: REJECT` / `VERDICT: UNDECIDED` のどれか。
終了コード: 0 = 判定が出た / それ以外 = 検査そのものの失敗
"""

from __future__ import annotations

import argparse
import re
import sys
from math import sqrt

from s28_analyze import LABELS, Z99, parse

A_CKPT = "sl_baseline_frozen_s22spat.pth"
AP_CKPT = "sl_baseline_frozen_s30v1b.pth"
B_CKPT = "sl_baseline_frozen_s30v2.pth"
GUARD = {"応答": -0.005, "立直": -0.01}


def read(path, a_ckpt, b_ckpt):
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    for side, ck in (("A", a_ckpt), ("B", b_ckpt)):
        if not re.search(rf"^\s*{side} = .*\({re.escape(ck)}\)", text, re.M):
            raise SystemExit(f"★ {path}: {side} が {ck} になっていない。取り違えを疑う")
    acc, mc = parse(text)
    out = {}
    for lab in LABELS:
        if lab not in acc or lab not in mc:
            raise SystemExit(f"★ {path}: {lab} の行が無い")
        n, a, b_acc, printed = acc[lab]
        b, c, printed_mc = mc[lab]
        diff = (b - c) / n
        se = sqrt(b + c) / n
        if abs(round(diff, 4) - printed_mc) > 0.00011 or abs(round(diff, 4) - printed) > 0.00011:
            raise SystemExit(f"★ {path} {lab}: 計算し直した差 {diff:+.5f} が印字と合わない")
        out[lab] = dict(n=n, a=a, b=b_acc, d=diff, se=se, lo=diff - Z99 * se, hi=diff + Z99 * se)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ab")
    ap.add_argument("apb")
    ap.add_argument("aap")
    cli = ap.parse_args()
    ab = read(cli.ab, A_CKPT, B_CKPT)
    apb = read(cli.apb, AP_CKPT, B_CKPT)
    aap = read(cli.aap, A_CKPT, AP_CKPT)

    print("=== 第三十段 特徴量 v2 の試走 (配対 McNemar、100 万検証行) ===")
    for name, r in (("AB   (v2 - s22spat)", ab), ("A'B  (v2 - s30v1b) ", apb), ("AA'  (s30v1b - s22spat)", aap)):
        print(f"--- {name}")
        for lab in LABELS:
            x = r[lab]
            print(f"  {lab}  n={x['n']:,}  {x['a']:.4f} -> {x['b']:.4f}  差 {x['d']:+.5f} ± {x['se']:.5f}"
                  f"  99% [{x['lo']:+.5f}, {x['hi']:+.5f}]")

    noise = abs(aap["打牌"]["d"])
    d1, d2 = ab["打牌"], apb["打牌"]
    print()
    print(f"  初期値の揺れの物差し N = |D_AA'| = {noise:.5f}")
    guards_ok = all(r[lab]["lo"] > g for r in (ab, apb) for lab, g in GUARD.items())
    for r, nm in ((ab, "AB"), (apb, "A'B")):
        for lab, g in GUARD.items():
            flag = "ok" if r[lab]["lo"] > g else "★ 下端が門槛を割る"
            print(f"  守り {nm} {lab}: 下端 {r[lab]['lo']:+.5f} > {g}  {flag}")

    if d1["lo"] > 0 and d2["lo"] > 0 and min(d1["d"], d2["d"]) > noise and guards_ok:
        verdict = "ADOPT"
        why = (f"打牌で v2 が両方の v1 腕に勝ち (下端 {d1['lo']:+.5f}, {d2['lo']:+.5f})、"
               f"差 {min(d1['d'], d2['d']):+.5f} が揺れ {noise:.5f} を超え、応答・立直の守りも通った")
    elif d1["hi"] < 0 and d2["hi"] < 0:
        verdict = "REJECT"
        why = f"打牌で v2 が両方の v1 腕より悪い (上端 {d1['hi']:+.5f}, {d2['hi']:+.5f})"
    else:
        verdict = "UNDECIDED"
        why = "採用・不採用のどちらの条件も満たさない"
    print()
    print(f"  判定: {why}")
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
