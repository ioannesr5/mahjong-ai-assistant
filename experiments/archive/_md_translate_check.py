"""翻訳の前後で **データが変わっていない** ことを機械的に確かめる。

【なぜ要るか 2026-08-29】
流水线进展.md は 2,890 行の記録で、中身のほとんどは測定値である。
これを日本語から中国語に直す作業で一番危ないのは文体ではなく、
**数字を書き換えてしまうこと**。人手で読み比べても見落とす。

そこで、文章以外の全てが不変であることを確認する:
  - 数値の並び (小数・カンマ区切り・パーセントを含む)
  - コードブロックの中身 (逐字。中の日本語注釈は規約どおり残す)
  - 行内 `code` の識別子・ファイル名
  - 見出しの階層と本数
  - 表の行数
"""

from __future__ import annotations

import argparse
import io
import re
import sys


def code_blocks(text: str) -> list[str]:
    out, cur, inb = [], [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            if inb:
                out.append("\n".join(cur)); cur = []; inb = False
            else:
                inb = True
            continue
        if inb:
            cur.append(line)
    return out


def strip_code(text: str) -> str:
    out, inb = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            inb = not inb
            continue
        if not inb:
            out.append(line)
    return "\n".join(out)


def numbers(text: str) -> list[str]:
    # 1,234.56 / 0.0331 / -0.28 / 95% などを拾う。全角は使われていない前提。
    return re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)


def inline_code(text: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", text)


def headings(text: str) -> list[str]:
    return [l.split(None, 1)[0] for l in text.split("\n") if re.match(r"^#{1,6} ", l)]


def table_rows(text: str) -> int:
    return sum(1 for l in text.split("\n") if l.strip().startswith("|"))


def report(name: str, a: list, b: list) -> bool:
    if a == b:
        print(f"  OK   {name}: {len(a)} 個が完全一致")
        return True
    print(f"  NG   {name}: 原文 {len(a)} 個 / 訳文 {len(b)} 個")
    # 最初の食い違いを出す
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "(無し)"
        y = b[i] if i < len(b) else "(無し)"
        if x != y:
            lo = max(0, i - 3)
            print(f"       {i} 番目で食い違い: 原文 {x!r} vs 訳文 {y!r}")
            print(f"       原文の前後: {a[lo:i+4]}")
            print(f"       訳文の前後: {b[lo:i+4]}")
            break
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--allow", help="承認済みの差異表。1 行に 原文<TAB>訳文")
    cli = ap.parse_args()

    A = io.open(cli.before, encoding="utf-8").read()
    B = io.open(cli.after, encoding="utf-8").read()

    ok = True
    print(f"原文 {len(A):,} 字 / 訳文 {len(B):,} 字")
    print("-" * 60)
    ok &= report("数値", numbers(A), numbers(B))
    ok &= report("コードブロック", code_blocks(A), code_blocks(B))
    # 行内 code は原則そのまま。ただし作者が書いた式の説明だけは訳す必要が
    # あるので、**明示的に承認した差異** だけを許す。無視ではなく宣言。
    ia = inline_code(A)
    if cli.allow:
        table = {}
        for line in io.open(cli.allow, encoding="utf-8"):
            if line.strip() and chr(9) in line:
                k, v = line.rstrip(chr(10)).split(chr(9), 1)
                table[k] = v
        hit = sum(1 for x in ia if x in table)
        ia = [table.get(x, x) for x in ia]
        print(f"  --   承認済みの行内 code 差異を {hit} 件適用した")
    ok &= report("行内 code", ia, inline_code(B))
    ok &= report("見出し", headings(A), headings(B))
    ra, rb = table_rows(A), table_rows(B)
    if ra == rb:
        print(f"  OK   表の行: {ra} 行")
    else:
        print(f"  NG   表の行: 原文 {ra} / 訳文 {rb}")
        ok = False

    ka = len(re.findall(r"[ぁ-んァ-ヶ]", strip_code(B)))
    print(f"  --   訳文のコード外に残った仮名: {ka} 文字")
    print("-" * 60)
    print("すべて一致" if ok else "★ 食い違いあり。直すこと")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
