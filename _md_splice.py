"""md の一部を差し替える。中国語化を章ごとに進めるための道具。

【なぜ行番号で指定しないか 2026-08-29】
差し替えると以降の行番号が全部ずれる。20 回以上繰り返す作業なので、
行番号を手で持ち回ると必ずどこかで 1 つずれる。
そこで **見出しの文字列** で範囲を決める:
  --from-heading で始まる行から、次の同じ階層 (または --until-heading) の直前まで。
差し替え後に必ず _md_translate_check.py を掛けること。
"""

from __future__ import annotations

import argparse
import io
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--new", required=True, help="差し替える中身のファイル")
    ap.add_argument("--from-heading", required=True, help="この文字列で始まる行から")
    ap.add_argument("--until-heading", required=True,
                    help="この文字列で始まる行の直前まで。末尾なら __EOF__")
    cli = ap.parse_args()

    lines = io.open(cli.file, encoding="utf-8").read().split("\n")
    new = io.open(cli.new, encoding="utf-8").read().rstrip("\n").split("\n")

    starts = [i for i, l in enumerate(lines) if l.startswith(cli.from_heading)]
    if len(starts) != 1:
        sys.exit(f"開始見出しが {len(starts)} 個見つかった (1 個でないと危ない): {cli.from_heading!r}")
    s = starts[0]

    if cli.until_heading == "__EOF__":
        e = len(lines)
    else:
        ends = [i for i, l in enumerate(lines) if l.startswith(cli.until_heading) and i > s]
        if len(ends) != 1:
            sys.exit(f"終了見出しが {len(ends)} 個見つかった: {cli.until_heading!r}")
        e = ends[0]

    out = lines[:s] + new + [""] + lines[e:]
    io.open(cli.file, "w", encoding="utf-8").write("\n".join(out))
    print(f"行 {s+1}-{e} ({e-s} 行) を {len(new)} 行に差し替えた")


if __name__ == "__main__":
    main()
