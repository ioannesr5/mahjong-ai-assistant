"""s25_analyze.py / s26_analyze.py の全ての落ち方を合成データで通す。

【なぜ】判定台本は長い連鎖の途中で走り、その終了コードで次の段が決まる。
一度も通したことの無い分岐が本番で初めて走ると、
「判定が出た」のか「検査が壊れた」のか区別できない (CLAUDE.md 第三条)。
ここでは各分岐を **狙って** 起こし、終了コードと文言を確かめる。

一時ディレクトリで走らせるので、仓库の .list / s25_rstar.txt 等は汚さない。
usage: python test_stage25_26_analyze.py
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


def write_csv(path, seeds, rank_fn):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("seed,rank,net\n")
        for s in sorted(seeds):
            fh.write(f"{s},{rank_fn(s)},0\n")


def write_list(stem, files):
    with open(f"{stem}.list", "w", encoding="utf-8") as fh:
        fh.write(",".join(files) + "\n")


def write_cfg(stem, **kw):
    base = {"danger_lambda": 0.0, "riichi_bias": 0.0, "oracle_danger_lambda": 0.0}
    base.update(kw)
    with open(f"{stem}.cfg", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(base) + "\n")


def run(script, arg):
    r = subprocess.run([sys.executable, os.path.join(REPO, script), arg],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, r.stdout + r.stderr


def expect(name, got_rc, want_rc, out, must):
    ok = got_rc == want_rc and must in out
    print(f"  [{'OK' if ok else 'NG'}] {name}: rc={got_rc} (期待 {want_rc})"
          f"{'' if must in out else f' / 「{must}」が出ない'}")
    if not ok:
        print(out[-1500:])
        raise SystemExit(f"★ {name} が期待どおりでない")


def noisy(seed_salt, shift):
    """種ごとに決まる 1..4 の順位。shift>0 で平均を下げる (強くなる)。"""
    def f(s):
        r = random.Random(s * 7919 + seed_salt).random()
        base = 1 + int(r * 4)
        if shift and random.Random(s * 104729 + seed_salt).random() < shift:
            base = max(1, base - 1)
        return base
    return f


def test_s26(tmp):
    os.chdir(tmp)
    keep_a = seed_set(1_000_000_000, 256, 0, 47)
    keep_full = seed_set(1_000_000_000, 256, 0, 141)
    # 基線: λ=0 は r1 全体 (idx 0..140) を持つ -> 絞り込みの経路を通る
    write_csv("s21_r1_a_p0.csv", keep_full, noisy(1, 0.0))
    write_csv("s24_lam10_r1_p0_c0.csv", keep_a, noisy(1, 0.02))

    print("=== s26 段階 A: oracle が圧倒的 -> 0 (遠く未飽和) ===")
    for L in (2, 4, 8):
        write_csv(f"o{L}.csv", keep_a, lambda s: 1)
        write_list(f"s26A_o{L}", [f"o{L}.csv"])
    rc, out = run("s26_analyze.py", "A")
    expect("A 遠く未飽和", rc, 0, out, "遠く未飽和")

    print("=== s26 段階 A: oracle が予測と同程度 -> 3 (段階 B へ) ===")
    for L in (2, 4, 8):
        write_csv(f"o{L}.csv", keep_a, noisy(1 + L, 0.02))
    rc, out = run("s26_analyze.py", "A")
    expect("A 言い切れない", rc, 3, out, "段階 B へ")

    print("=== s26 段階 A: 印が無い -> 検査の失敗 (0 でも 3 でもない) ===")
    os.remove("s26A_o4.list")
    rc, out = run("s26_analyze.py", "A")
    expect("A 印なし", rc, 1, out, "印 s26A_o4.list が無い")

    # 段階 B の準備
    keep_b = (seed_set(1_000_000_000, 256, 47, 94)
              | seed_set(1_300_000_000, 256, 0, 141)
              | seed_set(1_600_000_000, 256, 0, 141))
    lam0_seeds = keep_full | keep_b
    write_csv("s21_r1_a_p0.csv", lam0_seeds, noisy(1, 0.0))
    pred_seeds = keep_a | keep_b
    write_csv("s24_lam10_r1_p0_c0.csv", pred_seeds, noisy(1, 0.02))
    with open("s26_best.txt", "w", encoding="utf-8") as fh:
        fh.write("4\n")

    def b_arm(rank_fn, lam=4.0):
        write_csv("ob.csv", keep_b, rank_fn)
        for k in (1, 2, 3):
            write_list(f"s26B_r{k}", ["ob.csv"] if k == 1 else [])
            write_cfg(f"s26B_r{k}", oracle_danger_lambda=lam)

    print("=== s26 段階 B: 三格 ===")
    b_arm(lambda s: 1)
    rc, out = run("s26_analyze.py", "B")
    expect("B 遠く未飽和", rc, 0, out, "**遠く未飽和**")
    # 予測とほぼ同じ (1/97 の行だけ 1 段悪い) -> G は +0.008 前後、区間は ±0.02 の内側
    b_arm(lambda s: noisy(1, 0.02)(s) if s % 97 else min(4, noisy(1, 0.02)(s) + 1))
    rc, out = run("s26_analyze.py", "B")
    expect("B 飽和", rc, 0, out, "**飽和**")
    # 同じ乱数列で shift だけ 0.02 -> 0.067: G は約 -0.035 (-0.05 と -0.02 の間)
    b_arm(noisy(1, 0.067))
    rc, out = run("s26_analyze.py", "B")
    expect("B 中間", rc, 0, out, "**中間**")

    print("=== s26 段階 B: 予測と全行同一 -> SD=0 の閂で拒む ===")
    b_arm(noisy(1, 0.02))
    rc, out = run("s26_analyze.py", "B")
    expect("B 全行同一", rc, 1, out, "全行同一")

    print("=== s26 段階 B: 違う λ で走った腕 -> 拒む ===")
    b_arm(lambda s: 1, lam=8.0)
    rc, out = run("s26_analyze.py", "B")
    expect("B λ 食い違い", rc, 1, out, "で走っている")


def test_s25(tmp):
    os.chdir(tmp)
    keep_s = seed_set(1_870_000_000, 256, 0, 79)
    grid = {"m1": 0.0, "0": 0.0, "p1": 0.0, "p2": 0.0, "p3": 0.0}

    def screen_arms(shifts):
        # 档ごとに別の乱数 (salt) にする。同じにすると全行同一で SD=0 の閂に当たる
        for i, (k, sh) in enumerate(shifts.items()):
            write_csv(f"sc_{k}.csv", keep_s, noisy(50 + i, sh))
            write_list(f"s25s_r{k}", [f"sc_{k}.csv"])

    print("=== s25 篩い: 一档だけ良い -> 0、r* を書く ===")
    screen_arms(dict(grid, p2=0.10))
    rc, out = run("s25_analyze.py", "screen")
    expect("screen 選択", rc, 0, out, "r* = +2")
    with open("s25_rstar.txt", encoding="utf-8") as fh:
        assert fh.read().strip() == "2.0"

    print("=== s25 篩い: 0 だけが強い -> 3 ===")
    screen_arms(dict(grid, **{"0": 0.10}))
    rc, out = run("s25_analyze.py", "screen")
    expect("screen 全滅", rc, 3, out, "確認に進まない")

    # 確認 + 複製
    keep_c = seed_set(500_000_000, 256, 0, 423)
    keep_r = (seed_set(1_000_000_000, 256, 0, 141)
              | seed_set(1_300_000_000, 256, 0, 141)
              | seed_set(1_600_000_000, 256, 0, 141))
    write_csv("s23c_lam10_p0_c0.csv", keep_c, noisy(11, 0.0))
    write_csv("s24_lam10_r1_p0_c0.csv", keep_r, noisy(12, 0.0))
    with open("s25_rstar.txt", "w", encoding="utf-8") as fh:
        fh.write("2.0\n")

    def final_arms(sh_c, sh_r, riichi=2.0):
        write_csv("nc.csv", keep_c, noisy(11, sh_c))
        write_csv("nr.csv", keep_r, noisy(12, sh_r))
        write_list("s25c", ["nc.csv"])
        write_list("s25r1", ["nr.csv"])
        write_list("s25r2", [])
        write_list("s25r3", [])
        for st in ("s25c", "s25r1", "s25r2", "s25r3"):
            write_cfg(st, danger_lambda=10.0, riichi_bias=riichi)

    print("=== s25 判定: 両段とも改善 -> 採用 ===")
    final_arms(0.03, 0.03)
    rc, out = run("s25_analyze.py", "final")
    expect("final 採用", rc, 0, out, "**採用**")

    # 効果なし: 1/89 の行だけ **独立な乱数の順位** に差し替える。
    # 固定値 (1 位や 4 位) に差し替えると平均が系統的に動いて「有意」になってしまう
    # (初版はそう書いていて、未定ではなく合併破棄の分岐に落ちるところだった)。
    def null_c(s):
        return noisy(11, 0.0)(s) if s % 89 else noisy(911, 0.0)(s)

    def null_r(s):
        return noisy(12, 0.0)(s) if s % 89 else noisy(912, 0.0)(s)

    print("=== s25 判定: 効果なし -> 未定で 0 のまま ===")
    final_arms(0.0, 0.0)
    write_csv("nc.csv", keep_c, null_c)
    write_csv("nr.csv", keep_r, null_r)
    rc, out = run("s25_analyze.py", "final")
    expect("final 未定", rc, 0, out, "未定")

    print("=== s25 判定: 二段が食い違う -> 合併破棄 ===")
    final_arms(0.15, 0.0)
    write_csv("nr.csv", keep_r, null_r)
    rc, out = run("s25_analyze.py", "final")
    expect("final 不一致", rc, 0, out, "合併は破棄")

    print("=== s25 判定: 違う立直 bias で走った腕 -> 拒む ===")
    final_arms(0.03, 0.03, riichi=1.0)
    rc, out = run("s25_analyze.py", "final")
    expect("final cfg 食い違い", rc, 1, out, "で走っている")


def main():
    with tempfile.TemporaryDirectory() as t1:
        test_s26(t1)
        os.chdir(REPO)
    with tempfile.TemporaryDirectory() as t2:
        test_s25(t2)
        os.chdir(REPO)
    print("\n=== 全分岐が期待どおり ===")


if __name__ == "__main__":
    main()
