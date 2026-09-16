"""
牌効率だけで打つ簡単な打ち手 (試験の駆動用)。立直・和了・鳴きの状態を実際に作るために使う。

  打牌: 向聴数が最小になる牌のうち受け入れ枚数が最大のもの (同点は乱数)
  立直: できれば必ずする。和了: できれば必ずする
  鳴き: 確率 call_rate で鳴く (鳴き・副露・加槓の状態を作るため)。それ以外は見送る

モデルを使わないので速く、評価の物差しには使わない。
"""

from __future__ import annotations

import numpy as np

import actions as A
from hand_efficiency import NOT_HELD, discard_efficiency
from mahjong_env import tiles_from_obs
from mjai_parser import tiles_to_counts

CALLS = (A.PON, A.PON_RED, A.CHI_LEFT, A.CHI_MIDDLE, A.CHI_RIGHT,
         A.CHI_LEFT_RED, A.CHI_MIDDLE_RED, A.CHI_RIGHT_RED, A.MINKAN)


def greedy_action(wrapper, rng: np.random.Generator, call_rate: float = 0.3) -> int:
    legal = [int(x) for x in np.nonzero(wrapper._get_mask())[0]]
    for a in (A.TSUMO, A.RON, A.RIICHI):
        if a in legal:
            return a
    calls = [a for a in legal if a in CALLS]
    if calls and rng.random() < call_rate:
        return int(rng.choice(calls))
    for a in (A.ANKAN, A.KAKAN):
        if a in legal and rng.random() < call_rate:
            return a
    discards = [a for a in legal if a < 37]
    if not discards:
        for a in (A.PASS_RESPONSE, A.PASS_RIICHI):
            if a in legal:
                return a
        return int(rng.choice(legal))
    hand = tiles_from_obs(wrapper.env.get_obs(wrapper.current_player))
    H = tiles_to_counts(hand).astype(np.int64)
    if H.sum() % 3 != 2:
        return int(rng.choice(discards))
    r = discard_efficiency(H[None], np.full((1, 34), 2), np.array([False]))
    after = r["after"][0].astype(np.int64)
    score = np.where(after == NOT_HELD, 10**6, after * 1000 - r["ukeire"][0])
    best = []
    for a in discards:
        tid = a if a < 34 else (4, 13, 22)[a - 34]
        best.append((score[tid], rng.random(), a))
    return min(best)[2]
