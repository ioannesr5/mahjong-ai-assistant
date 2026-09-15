"""
特徴量 v2 の単体試験。期待値はすべて手で数えられる局面から作る (特征v2规格.md の各块に 1 つ以上)。

  .venv/Scripts/python.exe -m pytest -q test_feature_extractor_v2.py
"""

from __future__ import annotations

import numpy as np
import pytest
from mahjong.shanten import Shanten

import feature_extractor_v2 as F
from feature_extractor import DECISION_DISCARD, DECISION_RESPONSE, MahjongGameState, PlayerState
from mjai_parser import tiles_to_counts, waits_of_closed_hands, waits_of_hand

NAMES = [f"{n}m" for n in range(1, 10)] + [f"{n}p" for n in range(1, 10)] + [f"{n}s" for n in range(1, 10)] + list("ESWNPFC")
ID = {n: i for i, n in enumerate(NAMES)}
EXT = F.FeatureExtractorV2()


def make_state(hand, players=None, events=None, dora=(), decision=DECISION_DISCARD, target=None,
               target_actor=None, drawn=None, scores=None):
    players = players or [PlayerState(seat=i) for i in range(4)]
    if scores:
        for p, s in zip(players, scores):
            p.score = s
    return MahjongGameState(
        self_seat=0, players=players, closed_hand=list(hand), dora_indicators=list(dora),
        decision_type=decision, last_action_tile=target, last_action_actor=target_actor,
        drawn_tile=drawn, events=list(events or []),
    )


def disc(p: PlayerState, tile, tsumogiri=False, called=False):
    p.discards.append(tile)
    p.is_tsumogiri.append(tsumogiri)
    p.discard_called.append(called)


HAND14 = ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "E", "5m", "9p"]


# ------------------------------------------------------------------ 形
def test_shapes_and_names():
    out = EXT.extract(make_state(HAND14))
    assert out["state_u8"].shape == (130, 34) and out["state_u8"].dtype == np.uint8
    assert out["state_2d"].shape == (130, 4, 9)
    assert out["cond_vec"].shape == (66,)
    assert out["seq_hist"].shape == (128,) and (out["seq_hist"] == F.SEQ_PAD).all()
    assert len(F.CHANNEL_NAMES) == 130 and len(set(F.CHANNEL_NAMES)) == 130
    assert len(F.COND_NAMES) == 66 and len(set(F.COND_NAMES)) == 66


# ------------------------------------------------------------------ A / C
def test_dora_value_and_indicator_partition():
    events = [("dora", None, "9m", None), ("dora", None, "E", None), ("dora", None, "E", None)]
    out = EXT.extract(make_state(HAND14[:-3] + ["W", "N", "P"], dora=["9m", "E", "E"], events=events))
    T = out["state_u8"]
    assert T[F.CH_DORA1, ID["1m"]] == 1 and T[F.CH_DORA2, ID["1m"]] == 0
    assert T[F.CH_DORA1, ID["S"]] == 1 and T[F.CH_DORA2, ID["S"]] == 1
    assert T[F.CH_DORA_IND_FIRST].sum() == 1 and T[F.CH_DORA_IND_FIRST, ID["9m"]] == 1
    assert T[F.CH_DORA_IND_KAN, ID["E"]] == 2 and T[F.CH_DORA_IND_KAN].sum() == 2


def test_red_drawn_target():
    hand = ["5mr", "5p", "5sr"] + HAND14[3:-3] + ["W", "N"]
    out = EXT.extract(make_state(hand, drawn="N", target="3p", target_actor=2, decision=DECISION_RESPONSE))
    T = out["state_u8"]
    assert T[F.CH_RED].sum() == 2 and T[F.CH_RED, ID["5m"]] == 1 and T[F.CH_RED, ID["5s"]] == 1
    assert T[F.CH_DRAWN, ID["N"]] == 1 and T[F.CH_TARGET, ID["3p"]] == 1
    assert out["cond_vec"][25 + 1] == 1.0  # 対家 (rel 2) の打牌が対象


# ------------------------------------------------------------------ B / D / E
def test_called_discard_is_not_double_counted():
    players = [PlayerState(seat=i) for i in range(4)]
    disc(players[1], "5p", called=True)
    players[2].melds = [["5p", "5p", "5p"]]
    players[2].meld_types = ["pon"]
    players[2].meld_taken = ["5p"]
    events = [("dora", None, "1m", None), ("discard", 1, "5p", False), ("call", 2, "5p", "pon")]
    hand = ["5p", "1m", "2m", "3m", "4p", "6p", "7s", "8s", "9s", "E", "E", "S", "S", "W"]
    T = EXT.extract(make_state(hand, players, events, dora=["1m"]))["state_u8"]
    # 5p: 手 1 + ポン 3 = 4 枚見え → 未見 0 (二重に数えると 5 枚になり例外)
    assert T[F.CH_UNSEEN : F.CH_UNSEEN + 4, ID["5p"]].sum() == 0
    # 1m: 手 1 + 表示牌 1 → 未見 2
    assert T[F.CH_UNSEEN : F.CH_UNSEEN + 4, ID["1m"]].tolist() == [1, 1, 0, 0]
    b_disc1 = F.CH_DISC + F.DISC_W * 1
    assert T[b_disc1 + 12, ID["5p"]] == 1 and T[b_disc1 + 0, ID["5p"]] == 1
    b_meld2 = F.CH_MELD + F.MELD_W * 2
    assert T[b_meld2 + 4, ID["5p"]] == 1 and T[b_meld2 + 7, ID["5p"]] == 1


def test_chi_slots_are_separate():
    players = [PlayerState(seat=i) for i in range(4)]
    players[3].melds = [["2m", "3m", "4m"], ["3m", "4m", "5mr"]]
    players[3].meld_types = ["chi", "chi"]
    players[3].meld_taken = ["2m", "5mr"]
    T = EXT.extract(make_state(HAND14[3:] + ["W", "N", "P"], players))["state_u8"]
    b = F.CH_MELD + F.MELD_W * 3
    assert np.nonzero(T[b + 0])[0].tolist() == [1, 2, 3]
    assert np.nonzero(T[b + 1])[0].tolist() == [2, 3, 4]
    assert T[b + 2].sum() == 0 and T[b + 8, ID["5m"]] == 1
    assert T[b + 7, ID["2m"]] == 1 and T[b + 7, ID["5m"]] == 1


def test_discard_block():
    players = [PlayerState(seat=i) for i in range(4)]
    seq = [("1m", False), ("9p", True), ("E", False), ("2s", False), ("2s", True), ("7p", False), ("3m", True)]
    events = []
    for t, tg in seq:
        disc(players[1], t, tg)
        events.append(("discard", 1, t, tg))
    players[1].is_riichi = True
    players[1].riichi_turn = 3  # 2s 手切りで立直
    events.insert(3, ("riichi", 1, None, None))
    T = EXT.extract(make_state(HAND14, players, events))["state_u8"]
    b = F.CH_DISC + F.DISC_W * 1
    assert T[b + 1, ID["2s"]] == 1 and T[b + 2, ID["2s"]] == 0
    assert T[b + 4, ID["2s"]] == 1 and T[b + 5, ID["2s"]] == 1
    assert np.nonzero(T[b + 6])[0].tolist() == [ID["2s"]]
    assert set(np.nonzero(T[b + 7])[0].tolist()) == {ID["2s"], ID["7p"], ID["3m"]}
    assert set(np.nonzero(T[b + 8])[0].tolist()) == {ID["1m"], ID["9p"], ID["E"], ID["2s"], ID["7p"]}
    assert np.nonzero(T[b + 9])[0].tolist() == [ID["7p"]]   # 最後の手切り
    assert np.nonzero(T[b + 10])[0].tolist() == [ID["2s"]]  # その前の手切り
    assert set(np.nonzero(T[b + 11])[0].tolist()) == {ID["2s"], ID["7p"], ID["3m"]}
    cv = EXT.extract(make_state(HAND14, players, events))["cond_vec"]
    o = 28
    assert cv[o] == 1.0 and np.isclose(cv[o + 1], 3 / 18)   # 立直後 3 枚
    assert np.isclose(cv[o + 3], 1 / 18)                     # 最後の手切り (7p) の後に 1 枚
    assert np.isclose(cv[o + 5], 2 / 7) and np.isclose(cv[o + 6], 2 / 7) and np.isclose(cv[o + 7], 2 / 7)


def test_events_must_match_discards():
    players = [PlayerState(seat=i) for i in range(4)]
    disc(players[2], "1m")
    with pytest.raises(ValueError):
        EXT.extract(make_state(HAND14, players, events=[]))


# ------------------------------------------------------------------ F
def _riichi_scene():
    players = [PlayerState(seat=i) for i in range(4)]
    disc(players[1], "1s")
    players[1].is_riichi = True
    players[1].riichi_turn = 0
    disc(players[2], "4m")
    disc(players[3], "7p", tsumogiri=True)
    events = [("dora", None, "9s", None), ("riichi", 1, None, None), ("discard", 1, "1s", False),
              ("discard", 2, "4m", False), ("discard", 3, "7p", True)]
    hand = ["1m", "1m", "2p", "3p", "5s", "6s", "E", "E", "S", "W", "N", "P", "F", "C"]
    return players, events, hand


def test_pass_sets_and_suji_discard_decision():
    players, events, hand = _riichi_scene()
    T = EXT.extract(make_state(hand, players, events, dora=["9s"]))["state_u8"]
    b1 = F.CH_SAFE  # 下家 (立直者)
    assert np.nonzero(T[b1 + 0])[0].tolist() == [ID["1s"]]
    assert set(np.nonzero(T[b1 + 1])[0].tolist()) == {ID["4m"], ID["7p"]}
    assert set(np.nonzero(T[b1 + 2])[0].tolist()) == {ID["4m"], ID["7p"]}
    # S = {1s, 4m, 7p}: 1m・7m は両筋、4p (7p のみ)・4s (1s のみ) は片筋
    assert T[b1 + 3, ID["1m"]] == 1 and T[b1 + 3, ID["7m"]] == 1
    assert T[b1 + 4, ID["4p"]] == 1 and T[b1 + 4, ID["4s"]] == 1
    assert T[b1 + 3, ID["4m"]] == 0  # S の中の牌は筋に数えない
    assert T[b1 + 5, ID["5m"]] == 1 and T[b1 + 5, ID["1m"]] == 0 and T[b1 + 5, ID["E"]] == 0
    b2 = F.CH_SAFE + F.SAFE_W  # 対家: 最後の打牌 4m の後に 7p が出た
    assert np.nonzero(T[b2 + 2])[0].tolist() == [ID["7p"]]
    assert T[b2 + 1].sum() == 0


def test_response_target_is_not_yet_passed():
    players, events, hand = _riichi_scene()
    out = EXT.extract(make_state(hand[:13], players, events, dora=["9s"], decision=DECISION_RESPONSE,
                                 target="7p", target_actor=3))
    T = out["state_u8"]
    b1, b2 = F.CH_SAFE, F.CH_SAFE + F.SAFE_W
    assert T[b1 + 1, ID["7p"]] == 0 and T[b1 + 1, ID["4m"]] == 1
    assert T[b2 + 2].sum() == 0
    assert T[F.CH_SAFE + 2 * F.SAFE_W + 0, ID["7p"]] == 1  # 打者本人には現物


def test_chankan_response_does_not_exclude_last_discard():
    """搶槓の応答では最後の事件は加槓。直前の打牌 (7p) は既に通過済みとして数える"""
    players, events, hand = _riichi_scene()
    players[3].melds = [["7s", "7s", "7s", "7s"]]
    players[3].meld_types = ["kakan"]
    players[3].meld_taken = ["7s"]
    events = events + [("call", 3, "7s", "kakan")]
    T = EXT.extract(make_state(hand[:13], players, events, dora=["9s"], decision=DECISION_RESPONSE,
                               target="7s", target_actor=3))["state_u8"]
    b1, b2 = F.CH_SAFE, F.CH_SAFE + F.SAFE_W
    assert T[b1 + 1, ID["7p"]] == 1
    assert T[b2 + 2, ID["7p"]] == 1


# ------------------------------------------------------------------ G
def test_ryanmen_chance():
    hand = ["4m"] * 4 + ["1p", "2p", "3p", "5s", "6s", "7s", "E", "E", "S", "W"]
    T = EXT.extract(make_state(hand))["state_u8"]
    assert T[F.CH_NOCHANCE, ID["2m"]] == 1 and T[F.CH_NOCHANCE, ID["3m"]] == 1
    assert T[F.CH_NOCHANCE, ID["5m"]] == 0 and T[F.CH_NOCHANCE, ID["6m"]] == 0 and T[F.CH_NOCHANCE, ID["1m"]] == 0
    hand3 = ["4m"] * 3 + ["1p", "2p", "3p", "5s", "6s", "7s", "E", "E", "S", "W", "N"]
    T3 = EXT.extract(make_state(hand3))["state_u8"]
    assert T3[F.CH_NOCHANCE, ID["2m"]] == 0 and T3[F.CH_ONECHANCE, ID["2m"]] == 1 and T3[F.CH_ONECHANCE, ID["3m"]] == 1
    assert T3[F.CH_SHONPAI, ID["E"]] == 1  # 自分の手にあっても卓上に出ていなければ生張


# ------------------------------------------------------------------ H
def test_efficiency_14_tiles():
    out = EXT.extract(make_state(HAND14))
    T, cv = out["state_u8"], out["cond_vec"]
    assert set(np.nonzero(T[F.CH_EFF_KEEP])[0].tolist()) == {ID["5m"], ID["9p"]}
    assert T[F.CH_EFF_UKEIRE, ID["9p"]] == 3 and T[F.CH_EFF_UKEIRE, ID["5m"]] == 3
    assert set(np.nonzero(T[F.CH_EFF_WAIT])[0].tolist()) == {ID["5m"], ID["9p"]}
    assert cv[63] == 1.0 and np.isclose(cv[62], 3 / 40) and np.isclose(cv[59], 0.0)
    x = F.to_model_input(T)
    assert np.isclose(x[F.CH_EFF_UKEIRE].reshape(-1)[ID["9p"]], 3 / 16)


def test_efficiency_13_tiles_furiten():
    players = [PlayerState(seat=i) for i in range(4)]
    disc(players[0], "5m")
    events = [("discard", 0, "5m", False)]
    out = EXT.extract(make_state(HAND14[:-1], players, events, decision=DECISION_RESPONSE))
    T, cv = out["state_u8"], out["cond_vec"]
    assert np.nonzero(T[F.CH_EFF_WAIT])[0].tolist() == [ID["5m"]]
    assert cv[63] == 1.0 and cv[64] == 1.0 and np.isclose(cv[65], 2 / 12)


def test_call_improvement_matches_library():
    calc = Shanten()
    rng = np.random.default_rng(5)
    wall = np.repeat(np.arange(34), 4)
    checked = 0
    for _ in range(200):
        tiles = rng.choice(wall, 13, replace=False)
        hand = [NAMES[t] for t in tiles]
        T = EXT.extract(make_state(hand, decision=DECISION_RESPONSE))["state_u8"]
        H = tiles_to_counts(hand)
        # 「現在」は門前 13 枚なので七対子・国士も含めた向聴数 (鳴いた後は一般形しか無い)
        base = calc.calculate_shanten(H.tolist(), use_chiitoitsu=True, use_kokushi=True)
        for t in range(34):
            pon = False
            if H[t] >= 2:
                h = H.copy()
                h[t] -= 2
                pon = calc.calculate_shanten(h.tolist(), use_chiitoitsu=False, use_kokushi=False) < base
            chi = False
            if t < 27:
                n0 = t % 9
                for a, c in ((1, 2), (-1, 1), (-2, -1)):
                    if 0 <= n0 + a <= 8 and 0 <= n0 + c <= 8 and H[t + a] and H[t + c]:
                        h = H.copy()
                        h[t + a] -= 1
                        h[t + c] -= 1
                        chi |= calc.calculate_shanten(h.tolist(), use_chiitoitsu=False, use_kokushi=False) < base
            assert bool(T[F.CH_EFF_PON, t]) == pon and bool(T[F.CH_EFF_CHI, t]) == chi
            checked += pon + chi
    assert checked > 50  # 自明でないこと


# ------------------------------------------------------------------ 条件ベクトル
def test_rank_and_gaps():
    out = EXT.extract(make_state(HAND14, scores=[30000, 30000, 18000, 22000]))
    cv = out["cond_vec"]
    assert cv[16] == 1.0  # 同点は起家順: 席 0 が 1 位
    assert cv[20] == 0.0 and np.isclose(cv[21], 0.0)  # 下は同点の席 1
    out = EXT.extract(make_state(HAND14, scores=[22000, 30000, 18000, 30000]))
    cv = out["cond_vec"]
    assert cv[18] == 1.0 and np.isclose(cv[20], 0.8) and np.isclose(cv[21], 0.4)


# ------------------------------------------------------------------ 事件列
def test_event_tokens():
    assert F.encode_event(("discard", 2, "5p", True), 1) == 13 * 8 + 1 * 2 + 0
    assert F.encode_event(("call", 3, "3m", "chi"), 0) == 272 + 0 + 2 * 4 + 3
    assert F.encode_event(("call", 0, "E", "ankan"), 0) == 272 + 4 * 136 + 27 * 4
    assert F.encode_event(("call", 1, "9s", "minkan"), 0) == 272 + 2 * 136 + 26 * 4 + 1
    assert F.encode_event(("riichi", 2, None, None), 0) == 954
    assert F.encode_event(("dora", None, "C", None), 3) == 989
    events = [("discard", i % 4, "1m", False) for i in range(200)]
    seq = F.encode_events(events, 0)
    assert (seq != F.SEQ_PAD).all() and seq[0] == F.encode_event(events[72], 0)


# ------------------------------------------------------------------ ラベル修正
def test_closed_waits_fix_the_meld_merge_bug():
    closed = ["5m", "1p", "2p", "3p", "4p", "5p", "6p", "7s", "8s", "9s"]
    melds = [["2m", "3m", "4m"]]
    old = waits_of_hand(Shanten(), closed, melds)
    new = waits_of_closed_hands([closed], [melds])[0]
    assert old[ID["2m"]] == 1.0  # 旧関数は副露牌で塔子を組んでしまう
    assert np.nonzero(new)[0].tolist() == [ID["5m"]]
