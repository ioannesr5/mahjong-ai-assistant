"""原文から 1 章を抜き出す。訳文を **差し込む前に** 数字を突き合わせるため。

【なぜ 2026-08-29】
章を訳す -> 差し込む -> 全文検算 -> 数字が 1 つ合わない -> 直して差し込み直す、
を毎章 2〜4 回繰り返していた。差し込む前にその章だけで検算すれば 1 往復で済む。

  _md_extract.py --file orig.md --from-heading "## 十六、" --until-heading "## 十七、" --out seg.md
  _md_translate_check.py --before seg.md --after 訳文.md
"""

from __future__ import annotations

import argparse
import io
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--from-heading", required=True)
    ap.add_argument("--until-heading", required=True, help="末尾なら __EOF__")
    ap.add_argument("--out", required=True)
    cli = ap.parse_args()

    lines = io.open(cli.file, encoding="utf-8").read().split("\n")
    starts = [i for i, l in enumerate(lines) if l.startswith(cli.from_heading)]
    if len(starts) != 1:
        sys.exit(f"開始見出しが {len(starts)} 個: {cli.from_heading!r}")
    s = starts[0]
    if cli.until_heading == "__EOF__":
        e = len(lines)
    else:
        ends = [i for i, l in enumerate(lines) if l.startswith(cli.until_heading) and i > s]
        if len(ends) != 1:
            sys.exit(f"終了見出しが {len(ends)} 個: {cli.until_heading!r}")
        e = ends[0]
    io.open(cli.out, "w", encoding="utf-8").write("\n".join(lines[s:e]).rstrip("\n") + "\n")
    print(f"行 {s+1}-{e} ({e-s} 行) を {cli.out} に抜き出した")


if __name__ == "__main__":
    main()
