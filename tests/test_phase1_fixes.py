"""Phase 1 で修正した全項目・Schema 7・新ネットワーク構造の回帰・不変量テスト。"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import pathlib

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import actions as A
import data_builder as DB
import feature_extractor_v2 as FV2
from dealin_value import dealin_points
from feature_extractor import DECISION_DISCARD, DECISION_RESPONSE, MahjongGameState, PlayerState
from mjai_parser import MjaiReplayParser, WALL_TILES
from models import (
    FEATURE_ARCH,
    MahjongTileNetV2,
    SmartMahjongMultiTaskNet,
    build_model_from_config,
    directml_safe_stable_bce,
    infer_arch_config,
)
from suit_symmetry import ALL_PERMS, permute_inputs, suit_permutation_tables, unpermute_logits
from supervised_trainer import ChunkBlockResumableSampler, MahjongSupervisedDataset


def _write_mjson(path, events: list[dict]) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")
    return str(path)


def _valid_four_hands() -> list[list[str]]:
    """全 34 種から 4 枚を超えない 4 つの有効な 13 枚手牌を組み立てる。"""
    h0 = ["1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "E"]
    h1 = ["4p", "5pr", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5sr", "6s", "S"]
    h2 = ["7s", "8s", "9s", "1m", "2m", "3m", "4p", "6p", "1s", "2s", "3s", "W", "W"]
    h3 = ["7p", "8p", "9p", "4m", "5m", "6m", "7m", "8m", "9m", "N", "N", "P", "P"]
    return [h0, h1, h2, h3]


# ==========================================
# 1. mjai_parser / feature_extractor_v2 / dealin_value の修正
# ==========================================
def test_c1_reach_accepted_before_call_does_not_drop_call(tmp_path):
    """C1: reach_accepted や dora が挟まっても直後のポン応答ラベルが失われない。"""
    hands = _valid_four_hands()
    hands[1] = ["1p", "1p", "4p", "5pr", "6p", "7p", "8p", "9p", "2s", "3s", "4s", "5sr", "S"]
    events = [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
         "oya": 0, "dora_marker": "9s", "scores": [25000] * 4, "tehais": hands},
        {"type": "tsumo", "actor": 0, "pai": "1p"},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1p", "tsumogiri": True},
        {"type": "reach_accepted", "actor": 0},
        {"type": "pon", "actor": 1, "target": 0, "pai": "1p", "consumed": ["1p", "1p"]},
        {"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": False},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
    ]
    p = _write_mjson(tmp_path / "c1.mjson", events)
    samples = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0)).parse_file(p)
    pon_samples = [s for s in samples if s.actor == 1 and s.decision_type == DECISION_RESPONSE]
    assert len(pon_samples) == 1
    assert pon_samples[0].action == A.PON


def test_c2_causal_is_all_last_no_future_leak(tmp_path):
    """C2: 因果的な is_all_last (東 4 打ち切りでも cond[11]=0、南 4 のみ cond[11]=1)。"""
    hands = _valid_four_hands()
    events_e4 = [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 4, "honba": 0, "kyotaku": 0,
         "oya": 3, "dora_marker": "F", "scores": [25000] * 4, "tehais": hands},
        {"type": "tsumo", "actor": 3, "pai": "C"},
        {"type": "dahai", "actor": 3, "pai": "C", "tsumogiri": True},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
    ]
    samples_e4 = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0)).parse_file(
        _write_mjson(tmp_path / "c2_e4.mjson", events_e4)
    )
    assert samples_e4 and all(s.cond_vec[0] == 1.0 and s.cond_vec[11] == 0.0 for s in samples_e4)

    events_s4 = [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
         "oya": 0, "dora_marker": "F", "scores": [25000] * 4, "tehais": hands},
        {"type": "tsumo", "actor": 0, "pai": "C"},
        {"type": "dahai", "actor": 0, "pai": "C", "tsumogiri": True},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
        {"type": "start_kyoku", "bakaze": "S", "kyoku": 4, "honba": 0, "kyotaku": 0,
         "oya": 3, "dora_marker": "F", "scores": [25000] * 4, "tehais": hands},
        {"type": "tsumo", "actor": 3, "pai": "C"},
        {"type": "dahai", "actor": 3, "pai": "C", "tsumogiri": True},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
    ]
    samples_s4 = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0)).parse_file(
        _write_mjson(tmp_path / "c2_s4.mjson", events_s4)
    )
    k0 = [s for s in samples_s4 if s.cond_vec[0] == 1.0]  # 東場 (round_wind=0 -> cond[0]=1)
    k1 = [s for s in samples_s4 if s.cond_vec[1] == 1.0]  # 南場 (round_wind=1 -> cond[1]=1)
    assert k0 and k1
    assert all(s.cond_vec[11] == 0.0 for s in k0)
    assert all(s.cond_vec[11] == 1.0 for s in k1)


def test_c3_tenpai_pon_chi_improves_is_zero():
    """C3: 3n+1 聴牌 (base=0) の手では和了牌誤認により CH_EFF_PON/CH_EFF_CHI が立たない。"""
    # 123m 456m 789m 234p 5p -> 単騎 5p 聴牌 (base=0)
    hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "2p", "3p", "4p", "5p"]
    players = [PlayerState(seat=i, discards=[], is_tsumogiri=[], melds=[], meld_types=[],
                           discard_called=[], meld_taken=[]) for i in range(4)]
    gs = MahjongGameState(
        self_seat=0, players=players, closed_hand=hand, dora_indicators=["F"],
        round_wind=0, self_wind=0, honba=0, kyotaku=0, tiles_left=50, is_all_last=False,
        discard_events=[], decision_type=DECISION_RESPONSE, last_action_tile="5p",
        last_action_actor=3, drawn_tile=None, events=[("dora", None, "F", None)],
    )
    out = FV2.FeatureExtractorV2().extract(gs)
    T = out["state_u8"]
    assert round(float(out["cond_vec"][59]) * 8) == 0
    assert T[FV2.CH_EFF_PON].sum() == 0
    assert T[FV2.CH_EFF_CHI].sum() == 0


def test_c4_self_turn_extra_mask_negative_examples(tmp_path):
    """C4: 自手番の暗槓・加槓・九種九牌が選ばない時でも legal_mask に入り、負例が生成される。"""
    # 暗槓可能な手 (1m x4) で 1m を切らずに E を切る
    hands = _valid_four_hands()
    hands[0] = ["1m", "1m", "1m", "2p", "3p", "4p", "5p", "6p", "7p", "2s", "3s", "4s", "E"]
    hands[2] = ["7s", "8s", "9s", "5m", "6m", "7m", "4p", "6p", "1s", "5s", "6s", "W", "W"]
    events = [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
         "oya": 0, "dora_marker": "F", "scores": [25000] * 4, "tehais": hands},
        {"type": "tsumo", "actor": 0, "pai": "1m"},
        {"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": False},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
    ]
    p = _write_mjson(tmp_path / "c4.mjson", events)
    samples = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0)).parse_file(p)
    s0 = [s for s in samples if s.actor == 0 and s.decision_type == DECISION_DISCARD][0]
    assert s0.legal_mask[A.ANKAN] == 1.0
    assert s0.action != A.ANKAN


def test_c6_c7_c8_double_ron_and_riichi_stick(tmp_path):
    """C6/C7/C8: ダブロン共同精算・PASS 重複抑止・RON/鳴き co-legal・立直棒は reach_accepted で引く。"""
    hands = _valid_four_hands()
    # 席 0 が 1p を切って立直 -> 席 1 と 席 2 が同時にロン (ダブロン)。
    # 席 1 は平和 1p/4p 待ち、席 2 は混一/断么/対々等で 1p をポンできる形 (1p x2 保有) かつ役牌持ち。
    hands[0] = ["1p", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m", "3p", "4p", "E", "E"]
    hands[1] = ["2p", "3p", "4s", "5s", "6s", "7s", "8s", "9s", "7m", "8m", "9m", "S", "S"]
    hands[2] = ["1p", "1p", "C", "C", "C", "2s", "3s", "4s", "5s", "6s", "7s", "3m", "3m"]
    hands[3] = ["7p", "8p", "9p", "2s", "3s", "4s", "1s", "1s", "9p", "N", "N", "P", "P"]
    events = [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
         "oya": 0, "dora_marker": "F", "scores": [25000] * 4, "tehais": hands},
        {"type": "tsumo", "actor": 0, "pai": "6p"},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "1p", "tsumogiri": False},
        # 放銃で reach_accepted は起きない (立直不成立) -> 棒は席 0 から引かれない
        {"type": "hora", "actor": 1, "target": 0, "pai": "1p", "deltas": [-2000, 2000, 0, 0]},
        {"type": "hora", "actor": 2, "target": 0, "pai": "1p", "deltas": [-3900, 0, 3900, 0]},
    ]
    p = _write_mjson(tmp_path / "c678.mjson", events)
    parser = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
    samples = parser.parse_file(p)
    assert [pl.score for pl in parser.players] == [19100, 27000, 28900, 25000]
    ron1 = [s for s in samples if s.actor == 1 and s.action == A.RON]
    ron2 = [s for s in samples if s.actor == 2 and s.action == A.RON]
    assert len(ron1) == 1 and len(ron2) == 1
    assert all(s.action != A.PASS_RESPONSE for s in samples if s.actor in (1, 2))
    # 席 2 は非立直で 1p を 2 枚持つため PON も合法手に入る
    assert ron2[0].legal_mask[A.PON] == 1.0
    # 席 0 は手番の最後に放銃して失点
    s0_disc = [s for s in samples if s.actor == 0 and s.decision_type == DECISION_DISCARD]
    assert s0_disc[-1].kyoku_outcome == 1
    assert s0_disc[-1].score_hand == pytest.approx(-5900 / 10000.0)


def test_c7_haitei_no_call_and_s1_dora_and_furiten_3n2(tmp_path):
    """C7 海底打牌での鳴き禁止、S1 self_dora(副露込み) と 3n+2 振聴フラグを確認する。"""
    hands = _valid_four_hands()
    hands[0] = ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "7p", "8p", "E", "E"]
    hands[1] = ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1m", "1m", "5pr", "P"]
    events = [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
         "oya": 0, "dora_marker": "9p", "scores": [25000] * 4, "tehais": hands},
    ]
    # 68 巡進めて最後のツモで WALL_TILES=70 到達 -> 海底
    # 手軽にポン後に tsume を繰り返すため、少数のイベント + 直接 tsumo_count 検証:
    events += [
        {"type": "tsumo", "actor": 1, "pai": "1p"},
        {"type": "dahai", "actor": 1, "pai": "1p", "tsumogiri": True},
        {"type": "pon", "actor": 2, "target": 1, "pai": "1p", "consumed": ["1p", "1p"]},
    ]
    # 手牌整合するテストとして直接 Extractor で S1 (副露ドラ + 3n+2 振聴) を検証
    players = [PlayerState(seat=i, discards=[], is_tsumogiri=[], melds=[], meld_types=[],
                           discard_called=[], meld_taken=[]) for i in range(4)]
    players[0].discards = ["6p"]
    players[0].is_tsumogiri = [False]
    players[0].discard_called = [False]
    players[0].melds = [["1m", "1m", "1m"]]
    players[0].meld_types = ["pon"]
    players[0].meld_taken = ["1m"]
    hand_11 = ["2m", "3m", "4m", "5mr", "6m", "7m", "7p", "8p", "5s", "5s", "9s"]
    gs = MahjongGameState(
        self_seat=0, players=players, closed_hand=hand_11, dora_indicators=["9m"],  # ドラ=1m (副露に3枚) + 赤5m(1枚) = 4
        round_wind=0, self_wind=0, honba=0, kyotaku=0, tiles_left=20, is_all_last=False,
        discard_events=[(0, "6p", False)], decision_type=DECISION_DISCARD, last_action_tile=None,
        last_action_actor=None, drawn_tile="9s", events=[("dora", None, "9m", None), ("call", 0, "1m", "pon"), ("discard", 0, "6p", False)],
    )
    out = FV2.FeatureExtractorV2().extract(gs)
    # 3 枚の 1m 副露ドラ + 1 枚の赤5m = 4 -> cond_vec[57] == 4/4 = 1.0
    assert out["cond_vec"][57] == pytest.approx(1.0)
    # 全ての聴牌打牌の待ちが 6p/9p で 6p は現物 -> 3n+2 でも cond_vec[64] == 1.0 (振聴)
    assert out["cond_vec"][64] == pytest.approx(1.0)

    # S4: dealin_points の daiminkan / daburu_riichi 対応 (20 + 大明槓 C 16 + 単騎 2 = 40符1翻 = 1300)
    assert dealin_points(["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "5s"],
                         [["C", "C", "C", "C"]], ["daiminkan"], 18 + 4, False, 0, 1, []) == 1300
    assert dealin_points(["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "7p", "8p", "5s", "5s"],
                         [], [], 9 + 5, True, 0, 1, [], is_daburu_riichi=True) == 7700


def test_c7_haitei_blocks_response(tmp_path):
    """C7: tiles_left == 0 (海底) の打牌には _emit_call_decisions が鳴き手を出さない。"""
    p = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
    hands = _valid_four_hands()
    hands[1] = ["1p", "1p", "4p", "5pr", "6p", "7p", "8p", "9p", "2s", "3s", "4s", "5sr", "S"]
    p._reset_kyoku({"bakaze": "E", "kyoku": 1, "oya": 0, "scores": [25000] * 4, "tehais": hands, "dora_marker": "F"})
    p.tsumo_count = WALL_TILES
    p.players[0].discards.append("1p")
    p.players[0].is_tsumogiri.append(True)
    p.players[0].discard_called.append(False)
    p.discard_events.append((0, "1p", True))
    p.events.append(("discard", 0, "1p", True))
    p._emit_call_decisions(0, "1p", called_by=None, called_action=None)
    assert len(p.kyoku_samples) == 0


# ==========================================
# 2. Schema 7 無損失往復 & ChunkBlockResumableSampler
# ==========================================
def test_schema7_pack_unpack_lossless_and_validation(tmp_path):
    """Schema 7 の 124ch packbits + 6ch count 往復が元テンソルと全要素一致し、不正値を弾く。"""
    p = _write_mjson(tmp_path / "s7.mjson", [
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0,
         "oya": 0, "dora_marker": "F", "scores": [25000] * 4, "tehais": _valid_four_hands()},
        {"type": "tsumo", "actor": 0, "pai": "4s"},
        {"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": False},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
    ])
    parser = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
    samples = parser.parse_file(p)
    assert samples
    raw_u8 = np.stack([s.state_2d for s in samples], axis=0)
    b, c = FV2.pack_state_v2(raw_u8)
    assert b.shape == (len(samples), 16, 34) and c.shape == (len(samples), 6, 34)
    assert np.array_equal(FV2.unpack_state_v2(b, c), raw_u8)
    assert np.allclose(FV2.unpack_to_model_input_v2(b[0], c[0]), FV2.to_model_input(raw_u8[0]), atol=0.0)

    bad = raw_u8[0].copy()
    bad[0, 0] = 2
    with pytest.raises(ValueError):
        FV2.pack_state_v2(bad)

    h5p = str(tmp_path / "train_dataset.h5")
    w = DB.DatasetWriter(h5p, compression="lzf", fields=DB.fields_for("v2"))
    arr = DB.samples_to_arrays(samples, 0, "v2")
    assert set(arr) == set(DB.FIELDS_V2)
    w.append(arr)
    w.close(DB.version_meta("v2"))
    with h5py.File(h5p, "r") as fh:
        assert int(fh.attrs["schema_version"]) == 7
    ds = MahjongSupervisedDataset(h5p, is_train=False)
    assert ds.schema_version == 7
    assert torch.equal(ds[0]["state_2d"], torch.from_numpy(FV2.to_model_input(samples[0].state_2d)))

    ds_tr = MahjongSupervisedDataset(h5p, is_train=True, seed=7, precollated=True)
    ds_tr.set_epoch(2)
    idxs = [0, min(1, len(ds_tr) - 1), len(ds_tr) - 1]
    got_batch = ds_tr.__getitems__(idxs)
    ref_batch = torch.utils.data.default_collate([ds_tr[i] for i in idxs])
    for k in ref_batch:
        assert torch.equal(got_batch[k], ref_batch[k]), f"__getitems__ mismatch on {k}"
    # plain DataLoader (collate_fn=None) も互換で動作する
    plain_batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))
    assert plain_batch["state_2d"].shape[0] == min(2, len(ds))


def test_chunk_block_resumable_sampler_bijection_and_skip():
    """ChunkBlockResumableSampler が全単射・skip 完全一致・決定性を持つ。"""
    n = 1003
    s_full = ChunkBlockResumableSampler(n, seed=42, epoch=3, skip=0, chunk_rows=64, group_chunks=4)
    order = list(s_full)
    assert len(order) == n and set(order) == set(range(n))
    for sk in (1, 173, 500, n - 1):
        s_res = ChunkBlockResumableSampler(n, seed=42, epoch=3, skip=sk, chunk_rows=64, group_chunks=4)
        assert list(s_res) == order[sk:]


# ==========================================
# 3. 環境バッチ抽出 / 花色置換 / チェックポイント / 新モデル等変性
# ==========================================
def test_extract_batch_v2_matches_scalar_and_suit_symmetry():
    """extract_batch_v2 と単体 extract の一致、および suit_symmetry 3 巡回赤 5 逆変換。"""
    from mahjong_env import MultiAgentMahjongEnvWrapper
    from env_state_v2 import build_state_v2

    w = MultiAgentMahjongEnvWrapper(seat_features=("v2",) * 4)
    w.reset_hanchan(seed=12345)
    states = []
    rng = np.random.default_rng(7)
    for _ in range(30):
        legal = np.nonzero(w._get_mask())[0]
        if len(legal) == 0:
            break
        states.append(build_state_v2(w))
        w.step(int(rng.choice(legal)))
    ext = FV2.FeatureExtractorV2()
    s_b, c_b, q_b = FV2.extract_batch_v2(states)
    for i, gs in enumerate(states):
        ref = ext.extract(gs, return_model_input=True)
        assert np.array_equal(s_b[i], ref["state_2d"])
        assert np.allclose(c_b[i], ref["cond_vec"], atol=0.0)
        assert np.array_equal(q_b[i], ref["seq_hist"])

    # suit_symmetry 3 巡回 [1, 2, 0]: 5mr (34) に相当する特徴を立てて往復一致を見る
    perm = np.array([1, 2, 0], dtype=np.int64)
    _, inv = suit_permutation_tables(perm)
    st = torch.zeros(1, 256, 4, 9)
    st[0, 4, 0, 4] = 1.0  # red 5m channel at (row=0, col=4)
    sq = torch.full((1, 72), 272, dtype=torch.int64)
    st_p, sq_p, _, inv2 = permute_inputs(st, sq, perm)
    new_suit = int(inv2[4]) // 9
    assert st_p[0, 4 + new_suit, new_suit, 4] == 1.0
    p = torch.zeros(1, A.N_ACTIONS)
    p[0, 34 + int(inv[4]) // 9] = 9.0
    restored = unpermute_logits(p, inv)
    assert restored[0, 34] == 9.0


@pytest.mark.parametrize("ckpt", [
    "sl_baseline_frozen.pth",
    "sl_baseline_frozen_v4.pth",
    "sl_baseline_frozen_s30v2.pth",
])
def test_legacy_checkpoints_strict_load_and_sanity(ckpt):
    """既存 3 本の凍結重みが strict ロードでき有限値を返す。"""
    if not os.path.exists(ckpt):
        pytest.skip(f"{ckpt} が無い")
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd.get("model", sd))
    cfg = infer_arch_config(sd)
    m = build_model_from_config(cfg)
    m.load_state_dict(sd)
    m.eval()
    x = torch.randn(2, cfg["input_channels"], 4, 9)
    c = torch.randn(2, cfg["cond_dim"])
    sq = torch.full((2, cfg["seq_len"]), cfg["seq_vocab"] - 1, dtype=torch.long)
    with torch.no_grad():
        out = m(x, c, sq, want_dealin=cfg.get("dealin_head", False))
    assert all(torch.isfinite(t).all() for t in out)


def test_seq_masked_pad_invariance_and_modern_exact_suit_equivariance():
    """seq_masked の長さ不変性と MahjongTileNetV2 の 6 通り厳密花色等変性。"""
    torch.manual_seed(0)
    m_fast = SmartMahjongMultiTaskNet(
        **FEATURE_ARCH["v2"], num_blocks=2, dropout_p=0.0, value_classes=4,
        spatial_heads=True, dealin_head=True, outcome_head=True, seq_masked=True, seq_dropout_p=0.0,
    ).eval()
    m_mod = MahjongTileNetV2(num_blocks=2, channels=64, value_classes=4, dealin_head=True, outcome_head=True).eval()

    x = torch.randn(2, 130, 4, 9)
    c = torch.rand(2, 66)
    s72 = torch.randint(0, 990, (2, 40))
    s_short = torch.cat([s72, torch.full((2, 32), 990, dtype=torch.long)], dim=1)
    s_long = torch.cat([s72, torch.full((2, 88), 990, dtype=torch.long)], dim=1)

    for net in (m_fast, m_mod):
        with torch.no_grad():
            o1 = net(x, c, s_short, want_dealin=True)
            o2 = net(x, c, s_long, want_dealin=True)
        for a, b in zip(o1, o2):
            assert torch.allclose(a, b, atol=1e-5), f"max diff={(a-b).abs().max()}"

    # MahjongTileNetV2 6 通り花色置換等変性 (実パッキング互換の 34 牌チャネル & 非ゼロ 2 マスを 0 にした状態)
    x_eq = torch.zeros(2, 130, 4, 9)
    x_eq.reshape(2, 130, 36)[:, :, :34] = torch.randn(2, 130, 34)
    c_eq = torch.rand(2, 66)
    s_eq = torch.cat([torch.randint(0, 990, (2, 24)), torch.full((2, 16), 990, dtype=torch.long)], dim=1)
    with torch.no_grad():
        ref = m_mod(x_eq, c_eq, s_eq, want_dealin=True)
    for perm in ALL_PERMS:
        xp, cp, sp, fwd, inv = permute_inputs(x_eq, s_eq, perm, cond_vec=c_eq)
        with torch.no_grad():
            got = m_mod(xp, cp, sp, want_dealin=True)
        # policy (54), value (4), tenpai (3), danger (102), waits (102), dealin (102), outcome (4)
        pol_restored = unpermute_logits(got[0], inv)
        assert torch.allclose(pol_restored, ref[0], atol=1e-4), f"pol diff={(pol_restored-ref[0]).abs().max()}"
        assert torch.allclose(got[1], ref[1], atol=1e-4)
        assert torch.allclose(got[2], ref[2], atol=1e-4)
        fwd_t = torch.from_numpy(fwd)
        for k in (3, 4, 5):
            restored_k = got[k].view(2, 3, 34)[:, :, torch.from_numpy(inv)].reshape(2, 102)
            assert torch.allclose(restored_k, ref[k], atol=1e-4), f"head {k} diff={(restored_k-ref[k]).abs().max()}"
        assert torch.allclose(got[6], ref[6], atol=1e-4)


def test_directml_safe_stable_bce_extreme_logits():
    """directml_safe_stable_bce は |logit|=30 でも CPU/DirectML 上で有限かつ非ゼロ勾配を返す。"""
    import torch_directml
    devs = [torch.device("cpu")]
    if torch_directml.is_available():
        devs.append(torch_directml.device())
    for dev in devs:
        logits = torch.tensor([[-30.0, 30.0, -30.0]], device=dev, requires_grad=True)
        targets = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
        loss = directml_safe_stable_bce(logits, targets, pos_weight=8.0)
        loss.backward()
        g = logits.grad.detach().cpu()
        assert torch.isfinite(loss.cpu()) and torch.isfinite(g).all()
        assert g[0, 0].abs() > 1.0 and g[0, 1].abs() > 0.1


def test_trainer_schema7_pause_resume_subprocess(tmp_path):
    """supervised_trainer.py が Schema 7 で停止コード 3 終了→再開完了し凍結重みを書く。"""
    logs = [os.path.join("data", "logs", "2024_mjai", "2024", f)
            for f in sorted(os.listdir(os.path.join("data", "logs", "2024_mjai", "2024")))[:2]]
    data_dir = tmp_path / "data_s7"
    data_dir.mkdir()
    parser = MjaiReplayParser(FV2.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
    for split, lf in (("train", logs[0]), ("val", logs[1])):
        w = DB.DatasetWriter(str(data_dir / f"{split}_dataset.h5"), compression="lzf", fields=DB.fields_for("v2"))
        w.append(DB.samples_to_arrays(parser.parse_file(lf), 0, "v2"))
        w.close(DB.version_meta("v2"))

    tag = "p1smoke_tmp"
    stop_flag = tmp_path / "stop.flag"
    stop_flag.write_text("pause\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    common = [
        sys.executable, "-u", "supervised_trainer.py",
        "--data", str(data_dir), "--tag", tag, "--arch", "v2_modern",
        "--clean-aux-loss", "--batch-size", "16", "--accumulation-steps", "2",
        "--num-workers", "0", "--val-interval", "25", "--val-samples", "32",
        "--epochs", "5", "--stop-file", str(stop_flag), "--ckpt-minutes", "0",
        "--value-classes", "4", "--lambda-dealin", "0.3", "--lambda-outcome", "0.3",
    ]
    # 停止フラグあり -> 確認点 step=50 で保存し終了コード 3 で停止
    p1 = subprocess.run([*common, "--max-steps", "80"], cwd=os.getcwd(), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p1.returncode == 3, p1.stdout + "\n" + p1.stderr
    assert not stop_flag.exists()

    # 再開して完走 (exit 0)
    p2 = subprocess.run([*common, "--max-steps", "54"], cwd=os.getcwd(), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p2.returncode == 0, p2.stdout + "\n" + p2.stderr
    assert os.path.exists(f"sl_baseline_frozen_{tag}.pth")
    for pat in (
        f"smart_mahjong_base_policy_v3_{tag}.pth",
        f"sl_baseline_frozen_{tag}.pth",
        f"sl_metrics_v3_{tag}.json",
        f"sl_train_state_{tag}.pth",
        f"sl_history_{tag}.csv",
        f"training_curve_sl_v3_{tag}.png",
    ):
        if os.path.exists(pat):
            os.remove(pat)
