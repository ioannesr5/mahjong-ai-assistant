"""第二十七段の判定。s27_预登记.md 第三節をそのまま実装する。

問い: 推奨設定 (v4 + λ=10 + 立直 +2、以下「整套」) の効果は、
対戦相手を凍結 v3 から素の v4 に替えても成り立つか。

  主    v4 場で 整套 - 素 v4 の 99% 区間 (向き)
  副    交互作用 = (v4 場の効果) - (v3 場の効果)。**同じ牌山で種ごとに対にする**。
        v3 場の二腕は既存: 素 v4 = s21_r?_a、整套 = s25r1..3

終了コード: 0 = 判定が出た / それ以外 = 検査そのものの失敗
"""

from __future__ import annotations

import glob
import json
import sys

from paired_stats import ci99, load_ranks, mean, paired, read_list, seed_set

V3 = "sl_baseline_frozen.pth"
V4 = "sl_baseline_frozen_v4.pth"
N_IDS = 256


def check_cfg(stem, lam, riichi, ckpt_b):
    with open(f"{stem}.cfg", encoding="utf-8") as fh:
        cfg = json.loads(fh.read())
    got = (float(cfg["danger_lambda"]), float(cfg["riichi_bias"]), cfg["ckpt_b"],
           float(cfg["oracle_danger_lambda"]), cfg["ckpt_a"])
    want = (lam, riichi, ckpt_b, 0.0, V4)
    if got != want:
        raise SystemExit(f"★ {stem} の構成 {got} が期待 {want} と違う")


def arm(stems):
    files = []
    for s in stems:
        files += read_list(f"{s}.list")
    return files


def main():
    for k in (1, 2, 3):
        check_cfg(f"s27_plain_r{k}", 0.0, 0.0, V4)
        check_cfg(f"s27_pkg_r{k}", 10.0, 2.0, V4)
        check_cfg(f"s25r{k}", 10.0, 2.0, V3)

    keep = (seed_set(1_000_000_000, N_IDS, 0, 141)
            | seed_set(1_300_000_000, N_IDS, 0, 141)
            | seed_set(1_600_000_000, N_IDS, 0, 141))
    plain4 = load_ranks(arm([f"s27_plain_r{k}" for k in (1, 2, 3)]), keep)
    pkg4 = load_ranks(arm([f"s27_pkg_r{k}" for k in (1, 2, 3)]), keep)
    plain3 = load_ranks(sorted(glob.glob("s21_r?_a_p?.csv")), keep)
    pkg3 = load_ranks(arm([f"s25r{k}" for k in (1, 2, 3)]), keep)

    print(f"=== 第二十七段 対戦相手場の入れ替え (種基 1.0/1.3/1.6e9, {len(keep):,} 半荘) ===")
    print(f"  平均順位  v4 場: 素 {mean(plain4):.4f} / 整套 {mean(pkg4):.4f}")
    print(f"            v3 場: 素 {mean(plain3):.4f} / 整套 {mean(pkg3):.4f}")
    print(f"  (v4 場の「素」は 0 席も相手も素の v4 = 自己対局)")
    print()

    n, m4, sd4, se4 = paired(plain4, pkg4)
    lo, hi = ci99(m4, se4)
    print("  ===== 主: v4 場で 整套 - 素 v4 =====")
    print(f"  n={n:,}  差 {m4:+.5f} ± {se4:.5f}  z={m4 / se4:+.2f}  SD(差) {sd4:.4f}")
    print(f"  **99% 区間 [{lo:+.5f}, {hi:+.5f}]**")
    if hi < 0:
        print("  判定: **転移成立** (上端 < 0)。推奨を維持し、§56 の制限 1 を v4 場について解く")
    elif lo > 0:
        print("  判定: **v4 場では有害** (下端 > 0)。推奨を格下げ:")
        print("        v3 型の相手場に限って推奨し、一般用途の既定は素の v4")
    else:
        print("  判定: **転移を確認できない** (0 を跨ぐ)。推奨は「v3 場で確認済み」と明記して維持、旗は変えない")

    print()
    _, m3, sd3, se3 = paired(plain3, pkg3)
    lo3, hi3 = ci99(m3, se3)
    print(f"  [参照] v3 場で 整套 - 素 v4: 差 {m3:+.5f} ± {se3:.5f}  99% [{lo3:+.5f}, {hi3:+.5f}]")

    d4 = {s: pkg4[s] - plain4[s] for s in keep}
    d3 = {s: pkg3[s] - plain3[s] for s in keep}
    _, mi, sdi, sei = paired(d3, d4)
    loi, hii = ci99(mi, sei)
    print("  ===== 副: 交互作用 (v4 場の効果 - v3 場の効果、種ごとに対) =====")
    print(f"  差 {mi:+.5f} ± {sei:.5f}  z={mi / sei:+.2f}  99% [{loi:+.5f}, {hii:+.5f}]  SD {sdi:.4f}")
    if loi > 0:
        print("  読み: 効果は v4 場で **弱まる** (区間が 0 より上)")
    elif hii < 0:
        print("  読み: 効果は v4 場で **強まる** (区間が 0 より下)")
    else:
        print("  読み: 二つの場で効果の大きさが違うとは言えない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
