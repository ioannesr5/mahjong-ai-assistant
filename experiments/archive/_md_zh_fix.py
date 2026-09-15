"""中国語化に伴う機械的な直しを、**コードを壊さずに** 掛ける。

【なぜ道具にするか 2026-08-29】
最初に「数字の直後の半角カンマを全角に」を全文一括で掛けたところ、
行内 code の中の `epochs=1, 1x` まで `epochs=1，1x` に化けて識別子を壊した。
83 箇所を一度に触ったので、どれが壊れたか目では追えなかった。
守る範囲を先に決めてから触ること。

【術語表に入れてはいけないもの 2026-08-29】
「ドラ」を入れたら DirectML/ドライバ の語頭に食い付いて
「DirectML/宝牌イバ」に化けた。この文書に麻雀の意味の「ドラ」は 1 度も
出てこず、唯一の出現が「ドライバ」だった。短い片仮名を機械置換する前に、
**原文での全出現箇所を文脈ごと目で見ること**。18 箇所を見て誤爆はこの 1 件だった。

守るもの (絶対に触らない):
  - ``` で囲まれたコードブロックの中身
  - 行内の `...` の中身
"""

from __future__ import annotations

import argparse
import io
import re

KATAKANA_TERMS = [
    ("オーラス", "南四局"), ("リーチ", "立直"), ("テンパイ", "听牌"),
    ("シャンテン", "向听"), ("ベタオリ", "全防守"), ("メンゼン", "门清"),
    ("ロン", "荣和"), ("ツモ", "自摸"), ("ポン", "碰"), ("カン", "杠"),
    ("チー", "吃"), ("パス", "跳过"), ("ダマ", "默听"),
]


def protect_inline_code(line: str):
    """行内 `...` を伏せ字にして返す。戻り値は (伏せた行, 復元用リスト)。"""
    saved: list[str] = []

    def hide(m: re.Match) -> str:
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"

    return re.sub(r"`[^`\n]+`", hide, line), saved


def restore(line: str, saved: list[str]) -> str:
    for i, s in enumerate(saved):
        line = line.replace(f"\x00{i}\x00", s)
    return line


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--terms", action="store_true", help="片仮名の麻雀術語を中国語に")
    ap.add_argument("--commas", action="store_true",
                    help="数字の直後の半角カンマを全角読点に (コード外のみ)")
    cli = ap.parse_args()

    lines = io.open(cli.file, encoding="utf-8").read().split("\n")
    inb = False
    n_term = n_comma = 0
    for i, line in enumerate(lines):
        if line.startswith("```"):
            inb = not inb
            continue
        if inb:
            continue
        body, saved = protect_inline_code(line)
        if cli.terms:
            for a, b in KATAKANA_TERMS:
                if a in body:
                    n_term += body.count(a)
                    body = body.replace(a, b)
        if cli.commas:
            # 桁区切り (1,234) は後ろが数字なので触らない
            body, k = re.subn(r"(\d),(?![0-9])", lambda m: m.group(1) + "，", body)
            n_comma += k
        lines[i] = restore(body, saved)

    io.open(cli.file, "w", encoding="utf-8").write("\n".join(lines))
    print(f"術語 {n_term} 個 / カンマ {n_comma} 個を直した")


if __name__ == "__main__":
    main()
