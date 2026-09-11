"""第二十五段の判定。s25_预登记.md 第三・四節をそのまま実装する。

  python s25_analyze.py screen   篩い段: r* を選ぶ
  python s25_analyze.py final    確認段 + 複製段の合併で判定

【終了コード —— 三つの状態を分ける】
  screen: 0 = r* を選んだ (s25_rstar.txt に書く)
          3 = 四档とも 0 より良くない -> 確認に進まない (予め登録した終わり方)
  final:  0 = 判定が出た
  それ以外 = 検査そのものの失敗 -> 連鎖を止める
"""

from __future__ import annotations

import glob
import json
import math
import sys

from paired_stats import ci99, load_ranks, mean, paired, pool, read_list, seed_set

GRID = {"m1": -1.0, "0": 0.0, "p1": 1.0, "p2": 2.0, "p3": 3.0}
N_IDS = 256


def tag_of(v):
    for k, x in GRID.items():
        if x == v:
            return k
    raise SystemExit(f"★ {v} は網格に無い")


def screen():
    keep = seed_set(1_870_000_000, N_IDS, 0, 79)
    arms = {k: load_ranks(read_list(f"s25s_r{k}.list"), keep) for k in GRID}
    print(f"=== 第二十五段 篩い段 (種基 1.87e9, {len(keep):,} 半荘/档, λ=10 固定) ===")
    print("  (篩い段の数は選ぶためだけ。結論には引かない)")
    for k, v in GRID.items():
        line = f"  立直 bias {v:+.0f}: 平均順位 {mean(arms[k]):.4f}"
        if k != "0":
            n, m, sd, se = paired(arms["0"], arms[k])
            line += f"   0 との差 {m:+.4f} ± {se:.4f}  z={m / se:+.2f}  SD(差) {sd:.3f}"
        print(line)
    cands = [k for k in GRID if k != "0"]
    best = min(cands, key=lambda k: mean(arms[k]))
    print()
    if mean(arms[best]) >= mean(arms["0"]):
        print("  四档とも 0 より良くない -> 「v4 ではこの旋钮は効かない」。確認に進まない。")
        return 3
    with open("s25_rstar.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{GRID[best]}\n")
    print(f"  r* = {GRID[best]:+.0f} (bias≠0 の四档で平均順位が最も低い)。確認段へ。")
    return 0


def check_cfg(stem, rstar):
    with open(f"{stem}.cfg", encoding="utf-8") as fh:
        cfg = json.loads(fh.read())
    if float(cfg["riichi_bias"]) != rstar or float(cfg["danger_lambda"]) != 10.0:
        raise SystemExit(f"★ {stem} は立直 {cfg['riichi_bias']} / λ {cfg['danger_lambda']} "
                         f"で走っている。期待は立直 {rstar} / λ 10")


def final():
    with open("s25_rstar.txt", encoding="utf-8") as fh:
        rstar = float(fh.read().strip())
    for stem in ("s25c", "s25r1", "s25r2", "s25r3"):
        check_cfg(stem, rstar)

    keep_c = seed_set(500_000_000, N_IDS, 0, 423)
    base_c = load_ranks(sorted(glob.glob("s23c_lam10_p?_c?.csv")), keep_c)
    new_c = load_ranks(read_list("s25c.list"), keep_c)

    keep_r = (seed_set(1_000_000_000, N_IDS, 0, 141)
              | seed_set(1_300_000_000, N_IDS, 0, 141)
              | seed_set(1_600_000_000, N_IDS, 0, 141))
    base_r = load_ranks(sorted(glob.glob("s24_lam10_r?_p?_c?.csv")), keep_r)
    new_r = load_ranks(read_list("s25r1.list") + read_list("s25r2.list")
                       + read_list("s25r3.list"), keep_r)

    print(f"=== 第二十五段 判定 (立直 r*={rstar:+.0f} 対 0、どちらも v4 + λ=10) ===")
    est = []
    for label, a, b in (("確認 (種基 5e8)", base_c, new_c),
                        ("複製 (種基 1.0/1.3/1.6e9)", base_r, new_r)):
        n, m, sd, se = paired(a, b)
        lo, hi = ci99(m, se)
        print(f"  {label:<24} n={n:,}  差 {m:+.5f} ± {se:.5f}  z={m / se:+.2f}  "
              f"99% [{lo:+.5f}, {hi:+.5f}]  SD(差) {sd:.3f}  (描述)")
        est.append((m, se))

    (m1, s1), (m2, s2) = est
    zc = (m1 - m2) / math.sqrt(s1 ** 2 + s2 ** 2)
    print(f"\n  一致性: 確認 - 複製 = {m1 - m2:+.5f}  z={zc:+.2f}")
    if abs(zc) >= 3.0:
        print("  ★ 二段が z>=3 で食い違う。合併は破棄 -> 「未定」-> 立直 bias 0 のまま。")
        return 0

    pm, pse = pool(est)
    lo, hi = ci99(pm, pse)
    print("\n  ===== 合併 (逆分散加重。予め登録した主たる出力) =====")
    print(f"  差 {pm:+.5f} ± {pse:.5f}  z={pm / pse:+.2f}")
    print(f"  **99% 区間 [{lo:+.5f}, {hi:+.5f}]**\n")
    if hi < 0:
        print(f"  方向: r* が強い -> **採用**: v4 は λ=10 + 立直 bias {rstar:+.0f} を推奨")
    elif lo > 0:
        print("  方向: r* が弱い -> 0 のまま。篩いが選んだのは雑音で、しかも逆向きだった")
    else:
        print("  方向: 未定 -> 立直 bias 0 のまま (既定)")
    if lo > -0.02 and hi < 0.02:
        print("  大きさ: ±0.02 の内側 -> §30 の v3 点推定の量級より小さい")
    else:
        print("  大きさ: |値|>=0.02 を含む -> §30 の量級を排除できない")
    return 0


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("screen", "final"):
        raise SystemExit("usage: python s25_analyze.py screen|final")
    return screen() if sys.argv[1] == "screen" else final()


if __name__ == "__main__":
    sys.exit(main())
