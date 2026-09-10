"""1 腕ぶんの断片を足し合わせて、総量と種の重複を確かめる小さな閘。

【なぜ断片ごとの行数だけでは足りないか 2026-09-10】
第二十三段 確認段を時間方向にも分けたので、1 腕の断片が
「旧形式 1 本 (13,536 行)」と「新形式 3 本 (4,512 行 x 3)」の
**混在** になりうる。断片ごとに行数を見るやり方だと、

  ・過程を 1 本数え落として 7 過程ぶんで走り切る
  ・旧形式と新形式を両方渡して同じ種を二重に数える

のどちらも通してしまう。第二十一段の 108,288 は予め登録した数なので、
**足して 108,288 になること** を最後に一度、直接見る。

終了コード: 0 = 通った / 1 = 通らなかった。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", help="カンマ区切りの CSV 一覧")
    ap.add_argument("--want", type=int, required=True, help="予め登録した総量")
    cli = ap.parse_args()

    paths = [p for p in cli.files.split(",") if p]
    if not paths:
        print("★ 断片が 1 つも無い")
        return 1

    seen: dict[int, str] = {}
    dup = 0
    total = 0
    for p in paths:
        if not os.path.exists(p):
            print(f"★ {p} が無い")
            return 1
        with open(p, encoding="utf-8") as fh:
            n = 0
            for r in csv.DictReader(fh):
                s = int(r["seed"])
                if s in seen:
                    if dup < 5:
                        print(f"★ 種 {s} が {seen[s]} と {p} で重複")
                    dup += 1
                else:
                    seen[s] = p
                n += 1
        total += n

    print(f"[check] 断片 {len(paths)} 本 / 合計 {total} 行 / 相異なる種 {len(seen)}")
    if dup:
        print(f"★ 種の重複 {dup} 件。対応のある検定の前提が崩れる")
        return 1
    if total != cli.want:
        print(f"★ 合計 {total} 行。予め登録した {cli.want} と違う")
        return 1
    print(f"[check] 通った ({total} = 予め登録した値、重複なし)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
