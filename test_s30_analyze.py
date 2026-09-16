"""s30_analyze.py が 3 通りの判定と取り違えを撃ち分けるかを確かめる。

  python test_s30_analyze.py      終了コード 0 = 全部通った

偽のログは compare_checkpoints.py と同じ書式で作る (精度表と McNemar 表、A = / B = の行)。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from math import erfc, sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LABELS = ("打牌", "応答", "立直")
A, AP, B = "sl_baseline_frozen_s22spat.pth", "sl_baseline_frozen_s30v1b.pth", "sl_baseline_frozen_s30v2.pth"
N = {"打牌": 756000, "応答": 213000, "立直": 31000}
BASE = {"打牌": 0.7425, "応答": 0.9284, "立直": 0.8243}


def fake_log(ca, cb, deltas, disagree=0.08):
    """deltas[lab] = B - A の差 (件数で丸める)。食い違い対は n*disagree 件。"""
    lines = [f"  A = x  ({ca})", "      構成 {}", f"  B = y  ({cb})", "      構成 {}", "",
             "=" * 78, "【精度】", "=" * 78, f"  {'決定':6s} {'件数':>10s} {'A':>9s} {'B':>9s} {'B-A':>9s}"]
    mc = []
    for lab in LABELS:
        n = N[lab]
        nd = int(n * disagree)
        diff_cnt = int(round(deltas[lab] * n))
        ob = (nd + diff_cnt) // 2
        oa = nd - ob
        a = BASE[lab]
        b = a + (ob - oa) / n
        lines.append(f"  {lab:6s} {n:10,} {a:9.4f} {b:9.4f} {b - a:+9.4f}")
        d = (ob - oa) / n
        se = sqrt(nd) / n
        z = (ob - oa) / sqrt(nd)
        mc.append(f"  {lab:6s} {ob:10,} {oa:10,} {nd:9,} {d:+9.4f} {se:8.4f} {z:7.2f} {erfc(abs(z) / sqrt(2)):9.2e}")
    lines += ["", "=" * 78, "【McNemar — 食い違った対だけを数える】", "=" * 78, "  header"] + mc
    fh = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8")
    fh.write("\n".join(lines) + "\n")
    fh.close()
    return fh.name


def run(ab, apb, aap):
    p = subprocess.run([PY, os.path.join(HERE, "s30_analyze.py"), ab, apb, aap],
                       capture_output=True, text=True, encoding="utf-8", cwd=HERE)
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    return p.returncode, last, p.stdout + p.stderr


def d(disc, resp=0.0, riichi=0.0):
    return {"打牌": disc, "応答": resp, "立直": riichi}


def main() -> int:
    fails = 0

    def check(name, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print(f"  [{'OK' if ok else 'NG'}] {name}: {got!r}" + ("" if ok else f" (期待 {want!r})"))

    # 採用: 打牌 +0.004 で両腕に勝ち、揺れ 0.0005
    rc, last, _ = run(fake_log(A, B, d(0.004)), fake_log(AP, B, d(0.0035)), fake_log(A, AP, d(0.0005)))
    check("採用", (rc, last), (0, "VERDICT: ADOPT"))
    # 未定: 差が揺れより小さい
    rc, last, _ = run(fake_log(A, B, d(0.004)), fake_log(AP, B, d(0.0035)), fake_log(A, AP, d(0.005)))
    check("揺れ負け -> 未定", (rc, last), (0, "VERDICT: UNDECIDED"))
    # 未定: 立直の守りが割れる
    rc, last, _ = run(fake_log(A, B, d(0.004, riichi=-0.03)), fake_log(AP, B, d(0.0035)),
                      fake_log(A, AP, d(0.0005)))
    check("立直の守り -> 未定", (rc, last), (0, "VERDICT: UNDECIDED"))
    # 未定: 片方の腕にしか勝たない
    rc, last, _ = run(fake_log(A, B, d(0.004)), fake_log(AP, B, d(0.0)), fake_log(A, AP, d(0.0005)))
    check("片方だけ -> 未定", (rc, last), (0, "VERDICT: UNDECIDED"))
    # 不採用
    rc, last, _ = run(fake_log(A, B, d(-0.004)), fake_log(AP, B, d(-0.0035)), fake_log(A, AP, d(0.0005)))
    check("不採用", (rc, last), (0, "VERDICT: REJECT"))
    # 取り違え: AB のログに A' が入っている
    rc, last, _ = run(fake_log(AP, B, d(0.004)), fake_log(AP, B, d(0.0035)), fake_log(A, AP, d(0.0005)))
    check("取り違えは落ちる", rc != 0, True)
    # 取り違え: B と A が逆
    rc, last, _ = run(fake_log(B, A, d(-0.004)), fake_log(AP, B, d(0.0035)), fake_log(A, AP, d(0.0005)))
    check("A/B 逆は落ちる", rc != 0, True)

    print("=== 全部通った ===" if fails == 0 else f"=== {fails} 件失敗 ===")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
