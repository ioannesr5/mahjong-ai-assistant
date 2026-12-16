"""放銃したときに払う点数を、牌ごとに厳密に計算する (第二十九章 第 3 項)。

【なぜ要るか 2026-08-31】
今の danger ラベルは
    danger = waits * (1.0 if 立直 else 0.6)
という無次元の代理量で、修正式 `logit - λ * danger` の λ は純粋な魔数だった。
第三十五〜四十二章の八章ぶんが、この λ の脆さと格闘していたと言ってよい。
点数の次元を持たせれば、λ は「1 点あたり順位いくら」という実体のある量になる。

【0.6 が混ぜてしまっていた 2 つのこと】
  (a) 非立直の相手は押してこないかもしれない (押し引きの不確実性)
  (b) 非立直の相手は **役が無くてロンできない** かもしれない
実測: 123456m 789p 23499s のシャンポン聴牌は、非立直だと error='no_yaku' で
**ロンできない**。同じ手に立直が付けば 1 翻 40 符 1300 点。
0.6 という 1 つの係数はこの 2 つを混ぜていた。厳密計算は (b) をそのまま解く。

【費用】mahjong.HandCalculator.estimate_hand_value は実測 23 us/回。
聴牌の家の待ち牌だけ計算すればよいので 1 サンプルあたり平均 1.8 回程度。
1.06 億サンプルで 1.2 コア時間 (8 並列で 0.2 時間)。無視できる。

【この計算に **入れていない** もの】
  * 裏ドラ: 打牌時点では誰にも分からない。立直の期待打点は実際にはこれより高い
  * 一発 / 海底 / 嶺上: 状況依存で、平均的には小さい
  * 本場: 300 点 x 本場。局面依存だが値も小さい
  * 相手が実際に押すか / 見逃すか: これは (a) の側で、ここでは扱わない
つまりこのラベルは **「その牌でロンされたら確定で払う点数」** であって、
「放銃の期待失点」ではない。期待値にするには (a) の確率を別に掛ける必要がある。
学習側でどう使うかは supervised_trainer 側の設計に委ねる。
"""

from __future__ import annotations

from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld

from feature_extractor import parse_tile

# 赤 5 に割り当てられている 136 id (mahjong.constants と同じ)
RED_136 = {4: 16, 13: 52, 22: 88}

# mahjong ライブラリの風は 136 id で表す。EAST=27*4 ではなく 27。
WIND_BASE = 27

_MELD_KIND = {
    "chi": (Meld.CHI, True),
    "pon": (Meld.PON, True),
    "minkan": (Meld.KAN, True),
    "daiminkan": (Meld.KAN, True),
    "ankan": (Meld.KAN, False),
    "kakan": (Meld.SHOUMINKAN, True),
}

_CALC = HandCalculator()
# 天鳳のルール: 喰いタンあり、赤ドラあり
_RULES = OptionalRules(has_open_tanyao=True, has_aka_dora=True)


class _Alloc:
    """牌 id (34) から 136 id への割り当て。赤 5 は専用の枠に置く。

    赤ドラを 1 翻として数えるには、赤の 5 を 16 / 52 / 88 に置く必要がある。
    非赤の 5 が先にその枠を取ってしまうと赤ドラが数えられないので、
    **非赤は赤の枠を避ける**。ただし枠が足りなくなったら (赤無しルールで
    5 が 4 枚ある等) 予約を諦めて埋める。
    """

    def __init__(self) -> None:
        self.used: set[int] = set()

    def take(self, tid: int, red: bool) -> int:
        if red:
            v = RED_136.get(tid)
            if v is not None and v not in self.used:
                self.used.add(v)
                return v
        reserved = RED_136.get(tid)
        for k in range(4):
            v = tid * 4 + k
            if v in self.used or v == reserved:
                continue
            self.used.add(v)
            return v
        for k in range(4):
            v = tid * 4 + k
            if v not in self.used:
                self.used.add(v)
                return v
        return tid * 4          # 5 枚目 (あり得ない)。落ちるよりは重複を返す


def _to_136(alloc: _Alloc, tiles: list[str]) -> list[int]:
    out = []
    for t in tiles:
        tid, red = parse_tile(t)
        out.append(alloc.take(tid, red))
    return out


def dealin_points(
    hand: list[str],
    melds: list[list[str]],
    meld_types: list[str],
    win_tile_id: int,
    is_riichi: bool,
    round_wind: int,
    seat_wind: int,
    dora_indicators: list[str],
    is_daburu_riichi: bool = False,
) -> int:
    """win_tile_id (0..33) でロンされたとき、放銃者が払う点数。

    役が無くてロンできない場合は 0 を返す。
    """
    alloc = _Alloc()
    tiles136 = _to_136(alloc, hand)
    meld_objs = []
    for kind, meld in zip(meld_types, melds):
        entry = _MELD_KIND.get(kind)
        if entry is None:
            return 0                      # 知らない副露が来たら諦める (静かに壊れない)
        mtype, opened = entry
        ids = _to_136(alloc, meld)
        tiles136.extend(ids)
        meld_objs.append(Meld(meld_type=mtype, tiles=ids, opened=opened))

    win136 = alloc.take(win_tile_id, False)
    tiles136.append(win136)

    dora136 = _to_136(_Alloc(), dora_indicators)   # 表示牌は別枠で数えてよい

    cfg = HandConfig(
        is_tsumo=False,
        is_riichi=is_riichi,
        is_daburu_riichi=is_daburu_riichi,
        player_wind=WIND_BASE + seat_wind,
        round_wind=WIND_BASE + round_wind,
        options=_RULES,
    )
    try:
        r = _CALC.estimate_hand_value(
            tiles136, win136, melds=meld_objs or None,
            dora_indicators=dora136 or None, config=cfg,
        )
    except Exception:
        return 0
    if r.error or not r.cost:
        return 0                          # no_yaku を含む。ロンできない
    return int(r.cost.get("total", 0))


def dealin_points_34(
    hand: list[str],
    melds: list[list[str]],
    meld_types: list[str],
    waits34,
    is_riichi: bool,
    round_wind: int,
    seat_wind: int,
    dora_indicators: list[str],
    is_daburu_riichi: bool = False,
):
    """待ち牌 34 次元 (0/1) を受けて、各牌の放銃点数 34 次元を返す。

    待ちでない牌は 0。**待ちの牌だけ採点する** ので呼び出し回数は平均 1.7 回程度。
    """
    import numpy as np

    out = np.zeros(34, dtype=np.float32)
    for tid in np.nonzero(waits34)[0]:
        out[tid] = dealin_points(hand, melds, meld_types, int(tid), is_riichi,
                                 round_wind, seat_wind, dora_indicators,
                                 is_daburu_riichi=is_daburu_riichi)
    return out
