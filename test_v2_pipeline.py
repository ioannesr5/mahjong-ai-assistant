"""
特徴量 v2 の保存 (schema 6)・読み出し・花色置換・モデルの入口をつなげて確かめる。

  .venv/Scripts/python.exe -m pytest -q test_v2_pipeline.py

花色置換の試験は「期待値を手で書く」のではなく定義から作る:
実牌譜の局面 (MahjongGameState) の牌をすべて花色置換してから抽出したものと、
元の抽出結果に SuitPermutationAugmenterV2 を掛けたものが **全要素一致** しなければならない。
"""

from __future__ import annotations

import copy
import os

import h5py
import numpy as np
import pytest
import torch

import actions as A
import data_builder as DB
import feature_extractor_v2 as F
from feature_extractor import parse_tile
from models import FEATURE_ARCH, SmartMahjongMultiTaskNet, feature_version_of, infer_arch_config
from mjai_parser import MjaiReplayParser
from supervised_trainer import MahjongSupervisedDataset, SuitPermutationAugmenterV2, suit_permutation_tables

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "logs", "2024_mjai", "2024")
NAMES = [f"{n}m" for n in range(1, 10)] + [f"{n}p" for n in range(1, 10)] + [f"{n}s" for n in range(1, 10)] + list("ESWNPFC")
PERMS = [[1, 2, 0], [2, 0, 1], [1, 0, 2], [0, 2, 1], [2, 1, 0]]


def _log_files(n):
    files = sorted(os.listdir(LOG_DIR))
    pick = np.random.default_rng(2026).choice(len(files), size=n, replace=False)
    return [os.path.join(LOG_DIR, files[i]) for i in pick]


class _Capture(MjaiReplayParser):
    """サンプルと同時に、その局面の MahjongGameState を保存する"""

    def __init__(self, every=7):
        super().__init__(F.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
        self.every = every
        self.captured = []

    def _emit(self, seat, action, legal_mask, decision_type, last_tile=None, last_actor=None,
              drawn_tile=None, hand_override=None):
        before = len(self.kyoku_samples)
        super()._emit(seat, action, legal_mask, decision_type, last_tile, last_actor, drawn_tile, hand_override)
        if len(self.kyoku_samples) > before and (len(self.captured) + before) % self.every == 0:
            gs = self._game_state(seat, decision_type, last_tile, last_actor, drawn_tile, hand_override)
            self.captured.append((gs, self.kyoku_samples[-1]))


@pytest.fixture(scope="module")
def captured():
    p = _Capture()
    for path in _log_files(3):
        p.parse_file(path)
    assert len(p.captured) > 100
    return p.captured


def _perm_tile(tile: str, inverse: np.ndarray) -> str:
    tid, red = parse_tile(tile)
    new = NAMES[int(inverse[tid])]
    return new + "r" if red else new


def permute_state(gs, perm):
    """局面の牌を全て置換する。perm は「新しい花色 j の中身は元の花色 perm[j]」(学習器と同じ規約)。"""
    _, inverse = suit_permutation_tables(np.asarray(perm))
    g = copy.deepcopy(gs)
    f = lambda t: None if t is None else _perm_tile(t, inverse)  # noqa: E731
    g.closed_hand = [f(t) for t in g.closed_hand]
    g.dora_indicators = [f(t) for t in g.dora_indicators]
    g.last_action_tile = f(g.last_action_tile)
    g.drawn_tile = f(g.drawn_tile)
    for p in g.players:
        p.discards = [f(t) for t in p.discards]
        p.melds = [[f(t) for t in m] for m in p.melds]
        p.meld_taken = [f(t) for t in p.meld_taken]
    g.events = [(e[0], e[1], f(e[2]), e[3]) for e in g.events]
    return g


def test_augmenter_matches_permuted_extraction(captured):
    ext = F.FeatureExtractorV2()
    aug = SuitPermutationAugmenterV2(np.random.default_rng(0))
    n_checked = 0
    for gs, sample in captured[:120]:
        base = ext.extract(gs)
        for perm in PERMS:
            want = ext.extract(permute_state(gs, perm))
            waits = torch.from_numpy(sample.waits.copy())
            got = aug(torch.from_numpy(base["state_2d"]), torch.from_numpy(base["cond_vec"]), sample.action,
                      torch.from_numpy(sample.legal_mask.copy()), waits, waits.clone(),
                      torch.from_numpy(base["seq_hist"]), None, perm=perm)
            assert torch.equal(got[0], torch.from_numpy(want["state_2d"])), perm
            assert torch.allclose(got[1], torch.from_numpy(want["cond_vec"]), atol=1e-6), perm
            assert torch.equal(got[6], torch.from_numpy(want["seq_hist"])), perm
            # 正解手と合法手も、置換した局面の中で意味が通っていること
            if got[2] < 34:
                tid = got[2]
                hand_ids = [parse_tile(t)[0] for t in permute_state(gs, perm).closed_hand]
                assert tid in hand_ids or sample.action in (A.TSUMO,)
            assert got[3][got[2]] == 1.0
            n_checked += 1
    assert n_checked >= 500


def test_h5_roundtrip_and_dataset(tmp_path):
    parser = MjaiReplayParser(F.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
    path = str(tmp_path / "train_dataset.h5")
    w = DB.DatasetWriter(path, compression="lzf", fields=DB.fields_for("v2"))
    originals = []
    for gid, log in enumerate(_log_files(2)):
        samples = parser.parse_file(log)
        arrays = DB.samples_to_arrays(samples, gid, "v2")
        assert set(arrays) == set(DB.FIELDS_V2)
        w.append(arrays)
        originals += samples
    w.close(DB.version_meta("v2"))

    ds = MahjongSupervisedDataset(path, is_train=False)
    assert ds.v2 and ds.arch == FEATURE_ARCH["v2"] and len(ds) == len(originals)
    for i in (0, len(ds) // 2, len(ds) - 1):
        item = ds[i]
        assert torch.equal(item["state_2d"], torch.from_numpy(F.to_model_input(originals[i].state_2d)))
        assert torch.equal(item["cond_vec"], torch.from_numpy(originals[i].cond_vec))
        assert torch.equal(item["seq_hist"], torch.from_numpy(originals[i].seq_hist.astype(np.int64)))
        assert int(item["target_action"]) == originals[i].action

    # 学習用 (置換あり) でも形が崩れず、モデルが通る
    ds_tr = MahjongSupervisedDataset(path, is_train=True, seed=3)
    batch = [ds_tr[i] for i in range(8)]
    x = torch.stack([b["state_2d"] for b in batch])
    c = torch.stack([b["cond_vec"] for b in batch])
    s = torch.stack([b["seq_hist"] for b in batch])
    net = SmartMahjongMultiTaskNet(**ds.arch, num_blocks=2, value_classes=4, dealin_head=True, outcome_head=True)
    net.eval()
    with torch.no_grad():
        out = net(x, c, s, want_dealin=True)
    assert out[0].shape == (8, 54)
    cfg = infer_arch_config(net.state_dict())
    assert feature_version_of(cfg) == "v2" and cfg["num_blocks"] == 2

    with h5py.File(path, "r") as fh:
        assert int(fh.attrs["schema_version"]) in (6, 7) and len(eval(fh.attrs["channel_names"])) == 130


def test_dataset_rejects_mismatched_channel_scale(tmp_path):
    path = str(tmp_path / "bad.h5")
    w = DB.DatasetWriter(path, compression=None, fields=DB.fields_for("v2"))
    parser = MjaiReplayParser(F.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
    w.append(DB.samples_to_arrays(parser.parse_file(_log_files(1)[0]), 0, "v2"))
    meta = DB.version_meta("v2")
    meta["channel_scale"] = np.ones(130, dtype=np.float32)
    w.close(meta)
    with pytest.raises(ValueError):
        MahjongSupervisedDataset(path)
