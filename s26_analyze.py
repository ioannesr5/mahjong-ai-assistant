"""第二十六段の判定。s26_预登记.md 第三節をそのまま実装する。

  python s26_analyze.py A   段階 A (種基 1e9 の idx 0..46、12,032 半荘)
  python s26_analyze.py B   段階 B (選択に使っていない 96,256 半荘)

【終了コード —— 三つの状態を分ける (CLAUDE.md 第三条)】
  0  判定が出た (A なら「遠く未飽和」で終わり、B なら三格のどれか)
  3  A で「遠く未飽和」と言えなかった -> 段階 B へ進む
  それ以外 (SystemExit の文言は 1、traceback も 1)  検査そのものの失敗 -> 連鎖を止める
「段階 B へ進め」を 1 にすると、検査の失敗と区別がつかなくなる。

G = 平均順位(oracle 最良) - 平均順位(予測 λ=10)。負ほど「完全な危険度情報が
今の予測より多く値する」= 飽和から遠い。
"""

from __future__ import annotations

import glob
import json
import sys

from paired_stats import ci99, load_ranks, mean, paired, read_list, seed_set

ORACLE_LAMS = (2, 4, 8)
FAR = -0.05          # G の 99% 上端がこれより下なら「遠く未飽和」
SAT = 0.02           # G の 99% 区間が (-SAT, +SAT) に収まれば「飽和」
N_IDS = 256          # 8 過程 x 32 slot


def show(label, n, m, sd, se):
    lo, hi = ci99(m, se)
    print(f"  {label:<26} n={n:,}  差 {m:+.4f} ± {se:.4f}  z={m / se:+.2f}  "
          f"99% [{lo:+.4f}, {hi:+.4f}]  SD(差) {sd:.3f}")
    return lo, hi


def stage_a():
    keep = seed_set(1_000_000_000, N_IDS, 0, 47)
    lam0 = load_ranks(sorted(glob.glob("s21_r1_a_p?.csv")), keep)
    pred = load_ranks(sorted(glob.glob("s24_lam10_r1_p?_c0.csv")), keep)
    orc = {L: load_ranks(read_list(f"s26A_o{L}.list"), keep) for L in ORACLE_LAMS}

    print(f"=== 第二十六段 段階 A (種基 1e9, idx 0..46, {len(keep):,} 半荘) ===")
    print(f"  平均順位  v4 λ=0 {mean(lam0):.4f} / 予測 λ=10 {mean(pred):.4f} / "
          + " / ".join(f"oracle {L} {mean(orc[L]):.4f}" for L in ORACLE_LAMS))
    print()
    print("  [文脈] v3 では oracle λ=4 が -0.2783、予測の確認済み最良 -0.0331 (§32/§26)")
    show("予測 λ=10 - λ=0", *paired(lam0, pred))
    for L in ORACLE_LAMS:
        show(f"oracle {L} - λ=0 (天井)", *paired(lam0, orc[L]))
    best = min(ORACLE_LAMS, key=lambda L: mean(orc[L]))
    print(f"\n  oracle の最良 = λ {best} (同じ種で選んだので勝者の呪いを含む)")
    n, m, sd, se = paired(pred, orc[best])
    lo, hi = show(f"G = oracle {best} - 予測 10", n, m, sd, se)

    with open("s26_best.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{best}\n")
    print()
    if hi < FAR:
        print(f"  判定: 99% 上端 {hi:+.4f} < {FAR} -> **遠く未飽和**。段階 B は不要。")
        print("  §29 第 3 項は §35 どおり後回しのまま。")
        return 0
    print(f"  判定: 99% 上端 {hi:+.4f} >= {FAR} -> 段階 A では言い切れない。段階 B へ。")
    return 3


def stage_b():
    with open("s26_best.txt", encoding="utf-8") as fh:
        best = int(fh.read().strip())
    # 段階 B の腕が本当にその λ で走ったかを控えで確かめる
    for k in (1, 2, 3):
        with open(f"s26B_r{k}.cfg", encoding="utf-8") as fh:
            cfg = json.loads(fh.read())
        if float(cfg["oracle_danger_lambda"]) != float(best):
            raise SystemExit(f"★ s26B_r{k} は oracle λ={cfg['oracle_danger_lambda']} "
                             f"で走っている。選ばれたのは {best}")

    keep = (seed_set(1_000_000_000, N_IDS, 47, 94)
            | seed_set(1_300_000_000, N_IDS, 0, 141)
            | seed_set(1_600_000_000, N_IDS, 0, 141))
    lam0 = load_ranks(sorted(glob.glob("s21_r?_a_p?.csv")), keep)
    pred = load_ranks(sorted(glob.glob("s24_lam10_r?_p?_c?.csv")), keep)
    orc = load_ranks(read_list("s26B_r1.list") + read_list("s26B_r2.list")
                     + read_list("s26B_r3.list"), keep)

    print(f"=== 第二十六段 段階 B (選択に使っていない {len(keep):,} 半荘, oracle λ={best}) ===")
    print(f"  平均順位  v4 λ=0 {mean(lam0):.4f} / 予測 λ=10 {mean(pred):.4f} / "
          f"oracle {best} {mean(orc):.4f}")
    show("予測 λ=10 - λ=0", *paired(lam0, pred))
    show(f"oracle {best} - λ=0 (天井)", *paired(lam0, orc))
    lo, hi = show(f"G = oracle {best} - 予測 10", *paired(pred, orc))
    print()
    if hi < FAR:
        print(f"  判定: **遠く未飽和** (上端 {hi:+.4f} < {FAR})。§29 第 3 項は後回しのまま。")
    elif lo > -SAT and hi < SAT:
        print(f"  判定: **飽和** (区間が ±{SAT} の内側)。§35 の起動条件が成立。")
        print("  第 3 項を開けるかどうかは使用者が決める。")
    else:
        print("  判定: **中間**。起動条件の成立は主張しない。並べて報告する。")
    return 0


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("A", "B"):
        raise SystemExit("usage: python s26_analyze.py A|B")
    return stage_a() if sys.argv[1] == "A" else stage_b()


if __name__ == "__main__":
    sys.exit(main())
