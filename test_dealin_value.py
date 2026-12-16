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

def test_dealin_points():
    ok = True

    def check(name, got, want):
        nonlocal ok
        good = got == want
        print(f"  [{'OK' if good else '★NG'}] {name}: {got} (期待 {want})")
        if not good:
            ok = False

    # 待ち: 234m 567m 234p 78p 55s (13 枚) は 6p / 9p のリャンメン待ち。
    BASE = ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "7p", "8p", "5s", "5s"]
    SIX_P = 9 + 5           # 6p の牌 id = 14

    print("=== 1. 立直 + 平和 + タンヤオ、6p ロン ===")
    check("子 (自風 南=1)",
          dealin_points(BASE, [], [], SIX_P, True, 0, 1, []), 3900)
    check("親 (自風 東=0)",
          dealin_points(BASE, [], [], SIX_P, True, 0, 0, []), 5800)

    print("=== 2. 立直を外すと 2 翻 30 符 ===")
    check("子", dealin_points(BASE, [], [], SIX_P, False, 0, 1, []), 2000)
    check("親", dealin_points(BASE, [], [], SIX_P, False, 0, 0, []), 2900)

    print("=== 3. 赤 5s を 1 枚混ぜると 1 翻増える ===")
    red = BASE[:-1] + ["5sr"]
    check("子 (赤 1 枚)", dealin_points(red, [], [], SIX_P, True, 0, 1, []), 7700)

    print("=== 4. ドラ表示牌が乗ると増える ===")
    check("子 (ドラ 2)", dealin_points(BASE, [], [], SIX_P, True, 0, 1, ["4s"]), 8000)

    print("=== 5. 役無しはロンできない (0 を返す) ===")
    NOYAKU = ["1m", "2m", "3m", "4m", "5m", "6m", "7p", "8p", "9p",
              "2s", "3s", "4s", "9s"]
    NINE_S = 18 + 8         # 9s = 26
    check("非立直・役無し", dealin_points(NOYAKU, [], [], NINE_S, False, 0, 1, []), 0)
    v = dealin_points(NOYAKU, [], [], NINE_S, True, 0, 1, [])
    check("立直あり (点が付く)", v > 0, True)

    print("=== 6. 副露: 中のポンで役牌 1 翻 ===")
    PON_HAND = ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "5s"]
    PON_MELD = [["C", "C", "C"]]
    FIVE_S = 18 + 4
    got = dealin_points(PON_HAND, PON_MELD, ["pon"], FIVE_S, False, 0, 1, [])
    check("子 (中ポンのみ)", got, 1000)

    print("=== 7. 聴牌していない牌を渡したら 0 ===")
    check("待ちでない牌 (1m)", dealin_points(BASE, [], [], 0, True, 0, 1, []), 0)

    print("=== 8. 赤 5 の枠を非赤が奪わないこと ===")
    check("赤 5s の割り当て", dealin_points(red, [], [], SIX_P, True, 0, 1, []), 7700)

    assert ok, "dealin_value の検算に失敗しました"


if __name__ == "__main__":
    test_dealin_points()
    sys.exit(0)
