"""打者ごとの席数を **全牌譜で実測** する。

【なぜ要るか 2026-08-31】第二十九章は 4,000 半荘だけ見て
「1 人あたり約 395 席」「2 席以上の人が全席の 98.1%」と **外挿** していた。
打者の強さを条件にする案 (第 4 項) が成り立つかは、この分布そのものに懸かっている:

  * 1 人あたりの席数が少なければ、強さの推定が雑音に埋もれる
  * 席数の少ない人が全席の大半を占めるなら、条件を付けても大半の標本で効かない

start_game 行だけ読めばよいので、1 ファイル 1 行で済む。
"""

from __future__ import annotations

import glob
import gzip
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def first_line(path: str):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            e = json.loads(fh.readline())
        return e.get("names") if e.get("type") == "start_game" else None
    except Exception:
        return None


def main() -> None:
    files = sorted(glob.glob("data/logs/**/*.mjson", recursive=True))
    print(f"牌譜 {len(files):,} 個")
    seats = Counter()
    bad = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, names in enumerate(ex.map(first_line, files, chunksize=256)):
            if names is None:
                bad += 1
            else:
                seats.update(names)
            if i % 20000 == 0 and i:
                print(f"  {i:,}/{len(files):,}", flush=True)

    n_seat = sum(seats.values())
    c = np.array(sorted(seats.values()))
    print()
    print(f"読めなかった牌譜 {bad:,}")
    print(f"打者 {len(seats):,} 人 / 延べ {n_seat:,} 席 / 1 人あたり平均 {c.mean():.1f} 席")
    print(f"席数の分位: 中央 {np.median(c):.0f} / 75% {np.percentile(c,75):.0f} "
          f"/ 90% {np.percentile(c,90):.0f} / 99% {np.percentile(c,99):.0f} / 最大 {c.max():,}")
    print()
    print("  席数がこれ以上ある打者が、**全席のどれだけを占めるか**")
    print("  (条件を付けても、強さを推定できない打者の席では効かない)")
    for thr in (2, 10, 50, 100, 200, 400, 1000):
        covered = c[c >= thr].sum()
        print(f"    {thr:5d} 席以上: 打者 {int((c>=thr).sum()):6,} 人 / "
              f"全席の {covered/n_seat:6.1%}")
    print()
    # 放銃率のような行動統計は 1 席あたり約 8 局。SE の目安を出す。
    print("  行動統計の精度の目安 (1 席 ≒ 8 局、放銃率 ≒ 0.12 とする)")
    for thr in (50, 100, 200, 400):
        kyoku = thr * 8
        se = float(np.sqrt(0.12 * 0.88 / kyoku))
        print(f"    {thr:5d} 席 = {kyoku:6,} 局 -> 放銃率の SE {se:.4f}")
    print()
    print("  比較: 平均順位で強さを測ると SE は sqrt(1.12/半荘数)")
    for thr in (50, 100, 200, 400):
        print(f"    {thr:5d} 半荘 -> 平均順位の SE {np.sqrt(1.12/thr):.4f}")


if __name__ == "__main__":
    main()
