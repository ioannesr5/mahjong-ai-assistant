"""s27_analyze.py の全ての落ち方を合成データで通す。

主判定の三格 (転移成立 / 確認できない / 有害)、副の交互作用の読み (弱まる)、
構成の控えの食い違い、を狙って起こし、終了コードと文言を確かめる。
一時ディレクトリで走らせ、仓库の .list / .cfg は汚さない。
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from paired_stats import seed_set  # noqa: E402

V3 = "sl_baseline_frozen.pth"
V4 = "sl_baseline_frozen_v4.pth"
KEEP = (seed_set(1_000_000_000, 256, 0, 141)
        | seed_set(1_300_000_000, 256, 0, 141)
        | seed_set(1_600_000_000, 256, 0, 141))


def base_rank(s, salt):
    return 1 + int(random.Random(s * 7919 + salt).random() * 4)


def better(salt, p):
    def f(s):
        r = base_rank(s, salt)
        if random.Random(s * 104729 + salt).random() < p:
            r = max(1, r - 1)
        return r
    return f


def worse(salt, p):
    def f(s):
        r = base_rank(s, salt)
        if random.Random(s * 104729 + salt).random() < p:
            r = min(4, r + 1)
        return r
    return f


def null(salt):
    """1/89 の行だけ独立な乱数の順位に差し替える。平均は動かさず SD>0 にする。"""
    def f(s):
        return base_rank(s, salt) if s % 89 else base_rank(s, salt + 900)
    return f


def write_arm(stem, rank_fn, lam, riichi, ckpt_b):
    path = f"{stem}.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("seed,rank,net\n")
        for s in sorted(KEEP):
            fh.write(f"{s},{rank_fn(s)},0\n")
    for k in (1, 2, 3):
        with open(f"{stem}_r{k}.list", "w", encoding="utf-8") as fh:
            fh.write((path if k == 1 else "") + "\n")
        with open(f"{stem}_r{k}.cfg", "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"danger_lambda": lam, "riichi_bias": riichi,
                                 "ckpt_b": ckpt_b, "ckpt_a": V4,
                                 "oracle_danger_lambda": 0.0}) + "\n")


def setup(plain4, pkg4, plain3, pkg3, pkg4_riichi=2.0):
    write_arm("s27_plain", plain4, 0.0, 0.0, V4)
    write_arm("s27_pkg", pkg4, 10.0, pkg4_riichi, V4)
    write_arm("s25r_all", pkg3, 10.0, 2.0, V3)
    # s25r1..3 という名前で読むので付け替える
    for k in (1, 2, 3):
        os.replace(f"s25r_all_r{k}.list", f"s25r{k}.list")
        os.replace(f"s25r_all_r{k}.cfg", f"s25r{k}.cfg")
    with open("s21_r1_a_p0.csv", "w", encoding="utf-8", newline="") as fh:
        fh.write("seed,rank,net\n")
        for s in sorted(KEEP):
            fh.write(f"{s},{plain3(s)},0\n")


def run():
    r = subprocess.run([sys.executable, os.path.join(REPO, "s27_analyze.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


def expect(name, rc, want_rc, out, musts):
    miss = [m for m in musts if m not in out]
    ok = rc == want_rc and not miss
    print(f"  [{'OK' if ok else 'NG'}] {name}: rc={rc} (期待 {want_rc})"
          + (f" / 出ない: {miss}" if miss else ""))
    if not ok:
        print(out[-2000:])
        raise SystemExit(f"★ {name} が期待どおりでない")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)

        print("=== 転移成立 + 二場で同程度 ===")
        setup(better(1, 0.0), better(1, 0.05), better(2, 0.0), better(2, 0.05))
        rc, out = run()
        expect("転移成立", rc, 0, out, ["**転移成立**", "違うとは言えない"])

        print("=== v4 場で効果なし、v3 場では強い -> 確認できない + 弱まる ===")
        setup(better(1, 0.0), null(1), better(2, 0.0), better(2, 0.05))
        rc, out = run()
        expect("確認できない", rc, 0, out, ["**転移を確認できない**", "**弱まる**"])

        print("=== v4 場で有害 ===")
        setup(better(1, 0.0), worse(1, 0.05), better(2, 0.0), better(2, 0.05))
        rc, out = run()
        expect("有害", rc, 0, out, ["**v4 場では有害**"])

        print("=== 整套の腕が立直 1 で走っていた -> 拒む ===")
        setup(better(1, 0.0), better(1, 0.05), better(2, 0.0), better(2, 0.05),
              pkg4_riichi=1.0)
        rc, out = run()
        expect("構成違い", rc, 1, out, ["期待"])

        os.chdir(REPO)
    print("\n=== 全分岐が期待どおり ===")


if __name__ == "__main__":
    main()
