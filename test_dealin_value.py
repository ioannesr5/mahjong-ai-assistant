"""dealin_value.py の検算。**手で計算できる局面** だけを使う。

【なぜ手計算に限るか 2026-08-31】
このラベルは 152 時間の再学習の目標そのものになる。間違っていても損失は普通に
下がるので、学習を回してからでは気付けない。だから期待値は
「麻雀の点数計算として自分で確定できるもの」だけを使い、
ライブラリの出力をそのまま正解にはしない。
"""

from __future__ import annotations

import sys

from dealin_value import dealin_points

ok = True


def check(name, got, want):
    global ok
    good = got == want
    print(f"  [{'OK' if good else '★NG'}] {name}: {got} (期待 {want})")
    if not good:
        ok = False


# 待ち: 234m 567m 234p 78p 55s (13 枚) は 6p / 9p のリャンメン待ち。
BASE = ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "7p", "8p", "5s", "5s"]
SIX_P = 9 + 5           # 6p の牌 id = 14

print("=== 1. 立直 + 平和 + タンヤオ、6p ロン ===")
# 3 翻 30 符。子 3900 / 親 5800
check("子 (自風 南=1)",
      dealin_points(BASE, [], [], SIX_P, True, 0, 1, []), 3900)
check("親 (自風 東=0)",
      dealin_points(BASE, [], [], SIX_P, True, 0, 0, []), 5800)

print("=== 2. 立直を外すと 2 翻 30 符 ===")
# 平和 + タンヤオ = 2 翻 30 符。子 2000 / 親 2900
check("子", dealin_points(BASE, [], [], SIX_P, False, 0, 1, []), 2000)
check("親", dealin_points(BASE, [], [], SIX_P, False, 0, 0, []), 2900)

print("=== 3. 赤 5s を 1 枚混ぜると 1 翻増える ===")
# 立直 + 平和 + タンヤオ + 赤 1 = 4 翻 30 符。子 7700
red = BASE[:-1] + ["5sr"]
check("子 (赤 1 枚)", dealin_points(red, [], [], SIX_P, True, 0, 1, []), 7700)

print("=== 4. ドラ表示牌が乗ると増える ===")
# 表示牌 4s -> ドラは 5s。手に 5s が 2 枚あるので +2 翻。
# 立直 + 平和 + タンヤオ + ドラ 2 = 5 翻 = 満貫。子 8000
check("子 (ドラ 2)", dealin_points(BASE, [], [], SIX_P, True, 0, 1, ["4s"]), 8000)

print("=== 5. 役無しはロンできない (0 を返す) ===")
# 123456m 789p 23499s のシャンポン聴牌、9s ロン。
# 么九牌を含むのでタンヤオ無し、役牌無し、シャンポンなので平和も付かない。
NOYAKU = ["1m", "2m", "3m", "4m", "5m", "6m", "7p", "8p", "9p",
          "2s", "3s", "4s", "9s"]
NINE_S = 18 + 8         # 9s = 26
check("非立直・役無し", dealin_points(NOYAKU, [], [], NINE_S, False, 0, 1, []), 0)
print("     (同じ手に立直を付ければ点が付くことも確かめる)")
v = dealin_points(NOYAKU, [], [], NINE_S, True, 0, 1, [])
check("立直あり (点が付く)", v > 0, True)

print("=== 6. 副露: 中のポンで役牌 1 翻 ===")
# 手: 234m 567m 234p 5s5s + [C C C ポン] -> 13 枚相当
# 5s ロンでシャンポン… ではなく単騎。役牌 (中) 1 翻 30 符? を確認する。
PON_HAND = ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "5s"]
PON_MELD = [["C", "C", "C"]]
FIVE_S = 18 + 4
got = dealin_points(PON_HAND, PON_MELD, ["pon"], FIVE_S, False, 0, 1, [])
# 中ポンのみ = 1 翻。符は 20 + 単騎 2 + 中のポン (役牌の明刻) 4 = 26 -> 30 符
# 子 1 翻 30 符 = 1000
check("子 (中ポンのみ)", got, 1000)

print("=== 7. 聴牌していない牌を渡したら 0 ===")
check("待ちでない牌 (1m)", dealin_points(BASE, [], [], 0, True, 0, 1, []), 0)

print("=== 8. 赤 5 の枠を非赤が奪わないこと ===")
# 5s を 2 枚持ち、片方が赤。赤ドラが 1 翻として数えられれば 3 と同じ 7700。
# 割り当てを間違えて赤の枠 (88) を非赤が取ると、赤ドラが数えられず 5800 になる。
check("赤 5s の割り当て", dealin_points(red, [], [], SIX_P, True, 0, 1, []), 7700)

print()
print("=== 結果:", "全部通った" if ok else "★ 落ちた項目がある", "===")
sys.exit(0 if ok else 1)
