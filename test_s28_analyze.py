"""s28_analyze.py の全ての落ち方を確かめる。

夹具は第十七段の本物の出力 s17_compare.log。そこから数字だけを差し替えた
合成ログを作り、三格 (咬む / 咬まない / 未定) と三つの閂
(A/B の取り違え / 列の読み違い / 途中で切れたログ) を狙って起こす。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from math import sqrt

REPO = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(REPO, "s17_compare.log")
SMALL = "sl_baseline_frozen_rep_small.pth"
BIG = "sl_baseline_frozen_rep_big.pth"


def run(path, *extra):
    cmd = [sys.executable, os.path.join(REPO, "s28_analyze.py"), path,
           "--ckpt-small", SMALL, "--ckpt-big", BIG, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


def expect(name, rc, want, out, must):
    ok = rc == want and must in out
    print(f"  [{'OK' if ok else 'NG'}] {name}: rc={rc} (期待 {want})"
          + ("" if must in out else f" / 「{must}」が出ない"))
    if not ok:
        print(out[-1500:])
        raise SystemExit(f"★ {name} が期待どおりでない")


def with_discard(text, only_b, only_a):
    """打牌の McNemar 行と精度行を、指定した食い違い数に整合するよう書き換える。"""
    n = 756_396
    diff = (only_b - only_a) / n
    se = sqrt(only_b + only_a) / n
    a = 0.7364
    b = a + diff
    acc_old = re.search(r"^\s*打牌\s+756,396\s+.*$", text.split("【McNemar")[0], re.M).group(0)
    acc_new = f"  打牌        756,396 {a:9.4f} {b:9.4f} {diff:+9.4f}"
    mc_old = re.search(r"^\s*打牌\s+20,004\s+.*$", text, re.M).group(0)
    z = (only_b - only_a) / sqrt(only_b + only_a)
    mc_new = (f"  打牌     {only_b:10,} {only_a:10,} {only_b + only_a:9,} "
              f"{diff:+9.4f} {se:8.4f} {z:7.2f} 1.00e-10")
    assert acc_old in text and mc_old in text
    return text.replace(acc_old, acc_new, 1).replace(mc_old, mc_new, 1)


def main():
    with open(FIXTURE, encoding="utf-8", errors="replace") as fh:
        base = fh.read()
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, text):
            p = os.path.join(tmp, name)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
            return p

        print("=== 本物の第十七段: +0.0005、上端 0.0011 -> 咬まない ===")
        rc, out = run(write("real.log", base))
        expect("本物", rc, 0, out, "**4.73 周でも咬まない**")

        print("=== 差 +0.004 (下端 > 0.002) -> 咬む ===")
        # 食違い 40,000 対で B-A = +0.004 -> b-c = 3,026
        rc, out = run(write("bite.log", with_discard(base, 21_513, 18_487)))
        expect("咬む", rc, 0, out, "で重複が咬む**")

        print("=== 差 +0.002 ちょうど付近 -> 未定 ===")
        rc, out = run(write("mid.log", with_discard(base, 20_756, 19_244)))
        expect("未定", rc, 0, out, "**未定**")

        print("=== A/B を逆に渡す -> 拒む ===")
        swapped = base.replace(f"({SMALL})", "(TMP_X)").replace(f"({BIG})", f"({SMALL})") \
                      .replace("(TMP_X)", f"({BIG})")
        rc, out = run(write("swap.log", swapped))
        expect("取り違え", rc, 1, out, "取り違え")

        print("=== 精度表の B-A だけ書き換える (列の読み違いを模す) -> 拒む ===")
        acc_line = re.search(r"^\s*打牌\s+756,396\s+.*$", base.split("【McNemar")[0], re.M).group(0)
        broken = base.replace(acc_line, acc_line.replace("+0.0005", "+0.0031"), 1)
        assert broken != base
        rc, out = run(write("col.log", broken))
        expect("列の読み違い", rc, 1, out, "合わない")

        print("=== McNemar 表の前で切れたログ -> 拒む ===")
        rc, out = run(write("trunc.log", base.split("【McNemar")[0]))
        expect("途中で切れた", rc, 1, out, "McNemar 表が見当たらない")
    print("\n=== 全分岐が期待どおり ===")


if __name__ == "__main__":
    main()
