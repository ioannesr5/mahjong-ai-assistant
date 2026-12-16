"""
教師あり学習 (Supervised pre-training)

ネットワーク構造は models.py に集約済みで、本ファイルでは一切変更しない。

旧版からの主な修正:
  1. act_map の時限爆弾を撤去。旧 47 次元アクション空間のインデックス
     [45, 34, 37, 39, 41, 42] を 54 次元ヘッドにそのまま使っており、
     このまま再学習すると CHI->34(赤5m打牌)、PON->37(チー左) のように
     全ての鳴き/宣言の意味がずれるところだった。
     いまは mjai_parser が 54 次元の正解 ID を直接出力する。
  2. **動作レベルの合法手マスク** を適用する。
     旧 valid_mask は「そのサンプルが打牌か鳴きか」を表すサンプル単位のスカラーで、
     合法手マスクではなかった (= 54 クラス全部に対する無制約分類だった)。
  3. データ拡張の修正: 逆置換の誤り、t_waits / t_danger / seq_hist / legal_mask の
     非同期、麻雀の対称性ではない数字反転 (flip) を撤去。
  4. value loss を MSE から Huber へ (麻雀の点数分布は裾が重い)。
  5. t_waits の正例率は 0.8% 程度なので pos_weight を導入。
  6. 検証指標をヘッドごとに分離 (top-1 / top-3 / 合法手内 accuracy / AUC / AP)。
  7. 学習後に凍結ベースライン sl_baseline_frozen.pth を保存する。

usage:
    python supervised_trainer.py --data data_v4 --epochs 20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import sys
import time
from collections import OrderedDict

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, Sampler, Subset, default_collate
from tqdm import tqdm

import actions as A
from feature_extractor import SEQ_PAD_TOKEN
from models import (
    PLACEMENT_POINTS,
    DirectMLSafeAdamW,
    SmartMahjongMultiTaskNet,
    build_model_from_config,
    directml_safe_bce_with_logits,
    directml_safe_huber,
    directml_safe_stable_bce,
    directml_safe_weighted_bce,
)
from state_codec import unpack_state
import feature_extractor_v2 as FV2

# 成果物のパスは train_supervised_multitask(tag=...) の中で組み立てる。
# 既定 (tag="") のときは従来どおり sl_train_state.pth / sl_history.csv になる。

# 学習履歴 CSV の列。ここを変えたら既存ファイルは自動で退避される。
HISTORY_COLUMNS = (
    "step", "epoch", "lr", "train_loss", "val_loss",
    "acc_discard", "acc_response", "acc_riichi", "top3",
    "value_mae", "tenpai_acc", "waits_f1", "samples_per_sec", "grad_norm",
    "val_policy_loss",
)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def safe_replace(tmp: str, path: str, retries: int = 5, wait: float = 2.0) -> bool:
    """Windows の他プロセスによる一時的なロックを避けて原子的に置換する。"""
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError as exc:
            if attempt == retries - 1:
                print(f" -> [Warn] {path} の置換に {retries} 回失敗しました ({exc})。"
                      f"{tmp} を残して続行します")
                return False
            time.sleep(wait)
    return False


def atomic_save(obj, path: str) -> None:
    """
    一時ファイルに書いてから rename する。

    【なぜ必要か】sl_baseline_frozen.pth は検証のたびに上書きされる一方で、
    benchmark_agreement / probe_policy_behavior / rl_ppo_trainer が同時に読みうる。
    torch.save を直接使うと、書き込み途中のファイルを読まれて壊れる。
    os.replace は同一ボリューム上で原子的なので、読み手は常に完全な旧版か新版を見る。
    """
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    # 【追加 2026-08-26】Windows の os.replace は、対象を他プロセスが開いていると
    # PermissionError を投げる (ウイルス対策の走査、こちらのバックアップ用 cp など)。
    # 2026-08-25 13:48 に実際にこれで学習が落ちた。数日の学習を一度の置換失敗で
    # 殺す価値は無いので、数回粘ってから諦めて続行する。
    # tmp を消さないのが要点 — 中身は完成しているので、あとから拾える。
    # 実際 13:48 に残っていた .tmp は step 278,000 の完全なチェックポイントだった。
    safe_replace(tmp, path)


def atomic_write_json(obj, path: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
    safe_replace(tmp, path)


_SUIT_PERMS = (
    np.array([0, 1, 2], dtype=np.int64),
    np.array([0, 2, 1], dtype=np.int64),
    np.array([1, 0, 2], dtype=np.int64),
    np.array([1, 2, 0], dtype=np.int64),
    np.array([2, 0, 1], dtype=np.int64),
    np.array([2, 1, 0], dtype=np.int64),
)


_U64_C1 = np.uint64(0x9E3779B97F4A7C15)
_U64_C2 = np.uint64(0xBF58476D1CE4E5B9)
_U64_C3 = np.uint64(0x94D049BB133111EB)
_U64_30 = np.uint64(30)
_U64_27 = np.uint64(27)
_U64_31 = np.uint64(31)
_U64_6 = np.uint64(6)


def _det_perm3(seed: int, epoch: int, idx: int) -> np.ndarray:
    """(seed, epoch, idx) から決定的かつ無状態に 3 花色置換 (0..5) を返す。"""
    z = (int(seed) & 0xFFFFFFFFFFFFFFFF)
    z ^= ((int(epoch) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z ^= ((int(idx) + 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return _SUIT_PERMS[int(z % 6)]


def _det_perm3_ids(seed: int, epoch: int, idxs: np.ndarray) -> np.ndarray:
    """_det_perm3 とビット単位で一致する配列版の置換 ID (0..5) を返す。"""
    with np.errstate(over="ignore"):
        z0 = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF) ^ (np.uint64(int(epoch) & 0xFFFFFFFFFFFFFFFF) + _U64_C1)
        z0 = (z0 ^ (z0 >> _U64_30)) * _U64_C2
        z = z0 ^ (np.asarray(idxs, dtype=np.uint64) + _U64_C3)
        z = (z ^ (z >> _U64_27)) * _U64_C3
        z = z ^ (z >> _U64_31)
        return (z % _U64_6).astype(np.int64)

# ==========================================
# 1. 動的データ拡張 (花色置換のみ)
# ==========================================
def suit_permutation_tables(perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    花色置換 perm (新しい花色 j の中身は元の花色 perm[j]) に対応する牌インデックスの写像。

    返り値:
      forward[新しい牌ID] = 元の牌ID   … 状態やマスクを引き直すのに使う
      inverse[元の牌ID]   = 新しい牌ID … 正解ラベルを付け替えるのに使う
    """
    forward = np.arange(34, dtype=np.int64)
    for new_suit in range(3):
        old_suit = int(perm[new_suit])
        forward[new_suit * 9 : new_suit * 9 + 9] = np.arange(old_suit * 9, old_suit * 9 + 9)
    inverse = np.empty(34, dtype=np.int64)
    inverse[forward] = np.arange(34, dtype=np.int64)
    return forward, inverse


class SuitPermutationAugmenter:
    """
    花色 (萬子/筒子/索子) の置換によるデータ拡張。

    【修正点】
      * 赤ドラチャネル 4/5/6 は「チャネル番号そのものが花色」なので、
        行の置換とは **逆向き** の写像で入れ替える必要がある。
        旧コードは perm をそのまま使っており、3 巡回の置換 (全体の約 1/3) で
        赤ドラの花色がずれていた。
      * 状態だけでなく legal_mask / t_waits / t_danger / seq_hist も同時に置換する。
        旧コードは target_discard しか置換しておらず、
        「状態と待ち牌ラベルが食い違うサンプル」を量産していた。
      * 数字反転 (1..9 -> 9..1) は削除。ドラ表示牌の n -> n+1 という関係が
        反転すると n -> n-1 になり、麻雀として矛盾したドラ推論を教えてしまう。
    """

    RED_CHANNEL_BASE = 4  # チャネル 4/5/6 = 赤5m/赤5p/赤5s

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def __call__(self, state_2d, action, legal_mask, waits, danger, seq_hist, dealin=None, perm=None):
        """dealin (放銃点数 102) も牌ごとの量なので、同じ置換を掛ける。

        【2026-08-31 に足した】ここを忘れると
        「状態と点数ラベルが食い違うサンプル」を量産する。
        旧コードが target_discard しか置換していなかったのと同じ事故になる。
        None のときは何もしない (schema 4 の h5 との互換)。
        """
        perm = self.rng.permutation(3) if perm is None else np.asarray(perm, dtype=np.int64)
        if bool((perm == np.arange(3)).all()):
            return state_2d, action, legal_mask, waits, danger, seq_hist, dealin

        forward, inverse = suit_permutation_tables(perm)
        forward_t = torch.from_numpy(forward)
        inverse_t = torch.from_numpy(inverse)

        # --- 状態: 花色の行を入れ替える (全 256 チャネル共通) ---
        new_state = state_2d.clone()
        new_state[:, :3, :] = state_2d[:, torch.from_numpy(perm.copy()), :]
        # --- 赤ドラチャネルはチャネル番号自体が花色なので逆写像で付け替える ---
        base = self.RED_CHANNEL_BASE
        red = new_state[base : base + 3].clone()
        for old_suit in range(3):
            new_suit = int(inverse[old_suit * 9]) // 9
            new_state[base + new_suit] = red[old_suit]
        state_2d = new_state

        # --- 正解アクション: 打牌 (0..33) と赤ドラ打牌 (34..36) のみ花色に依存 ---
        action = int(action)
        if action < 34:
            action = int(inverse[action])
        elif action < 37:
            action = 34 + int(inverse[(action - 34) * 9 + 4]) // 9

        # --- 合法手マスク ---
        new_mask = legal_mask.clone()
        new_mask[:34] = legal_mask[forward_t]
        red_src = torch.tensor([34 + int(forward[s * 9]) // 9 for s in range(3)])
        new_mask[34:37] = legal_mask[red_src]
        legal_mask = new_mask

        # --- 待ち牌 / 危険度 / 放銃点数 (3家 x 34) ---
        waits = waits.view(3, 34)[:, forward_t].reshape(-1)
        danger = danger.view(3, 34)[:, forward_t].reshape(-1)
        if dealin is not None:
            dealin = dealin.view(3, 34)[:, forward_t].reshape(-1)

        # --- 系列トークン: token = tile_id*8 + rel*2 + cut。牌 ID 部分だけ置換 ---
        pad = seq_hist == SEQ_PAD_TOKEN
        tile_ids = torch.div(seq_hist, 8, rounding_mode="floor").clamp(0, 33)
        rest = seq_hist - tile_ids * 8
        seq_hist = torch.where(pad, seq_hist, inverse_t[tile_ids] * 8 + rest)

        return state_2d, action, legal_mask, waits, danger, seq_hist, dealin


class SuitPermutationAugmenterV2:
    """特徴量 v2 (schema 6) の花色置換。定義は 特征v2规格.md 第五節。

    v2 の牌面テンソルは全通道が逐牌なので、行 (花色) の入れ替えだけでよい (v1 の赤ドラ通道の逆写像は不要)。
    条件ベクトルでは 3 人の対手の「萬/筒/索の占比」だけが花色に依存する。
    系列は 打牌 / 鳴き / ドラ表示 の 3 種類の事件が牌を持つ。立直宣言と填充符は動かない。

    正しさは test_v2_pipeline.py で「牌譜の局面そのものの花色を入れ替えてから抽出したもの」と
    全要素一致することで確かめる (手で書いた期待値ではなく、定義からの一致)。
    """

    COND_SUIT_FRAC = (28 + 5, 37 + 5, 46 + 5)  # 各対手の 萬/筒/索 占比の先頭 (COND_NAMES の opp*_frac_man)

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def __call__(self, state_2d, cond_vec, action, legal_mask, waits, danger, seq_hist, dealin=None, perm=None):
        if perm is None:
            perm = self.rng.permutation(3)
        perm = np.asarray(perm)
        if bool((perm == np.arange(3)).all()):
            return state_2d, cond_vec, action, legal_mask, waits, danger, seq_hist, dealin
        forward, inverse = suit_permutation_tables(perm)
        forward_t = torch.from_numpy(forward)
        inverse_t = torch.from_numpy(inverse)

        new_state = state_2d.clone()
        new_state[:, :3, :] = state_2d[:, torch.from_numpy(perm.copy()), :]

        new_cond = cond_vec.clone()
        for o in self.COND_SUIT_FRAC:
            for s in range(3):
                new_cond[o + s] = cond_vec[o + int(perm[s])]

        action = int(action)
        if action < 34:
            action = int(inverse[action])
        elif action < 37:
            action = 34 + int(inverse[(action - 34) * 9 + 4]) // 9
        new_mask = legal_mask.clone()
        new_mask[:34] = legal_mask[forward_t]
        red_src = torch.tensor([34 + int(forward[s * 9]) // 9 for s in range(3)])
        new_mask[34:37] = legal_mask[red_src]

        waits = waits.view(3, 34)[:, forward_t].reshape(-1)
        danger = danger.view(3, 34)[:, forward_t].reshape(-1)
        if dealin is not None:
            dealin = dealin.view(3, 34)[:, forward_t].reshape(-1)

        t = seq_hist
        new_seq = t.clone()
        disc = t < 272
        call = (t >= 272) & (t < 952)
        dora = (t >= 956) & (t < 990)
        if disc.any():
            td = t[disc]
            new_seq[disc] = inverse_t[td // 8] * 8 + td % 8
        if call.any():
            x = t[call] - 272
            rest = x % 136
            new_seq[call] = 272 + (x // 136) * 136 + inverse_t[rest // 4] * 4 + rest % 4
        if dora.any():
            new_seq[dora] = 956 + inverse_t[t[dora] - 956]
        return new_state, new_cond, action, new_mask, waits, danger, new_seq, dealin


# ==========================================
# 2. データセット
# ==========================================
def _assert_virtual_sources_present(f, h5_path: str) -> None:
    """VDS (分片式データセット) なら、全分片が揃っていることを確かめる。

    【なぜ要るか 2026-09-15】h5py の仮想データセットは、元の分片ファイルが欠けていても
    **例外を出さずにその範囲を 0 で返す** (実測)。そのまま学習すると、
    CLAUDE.md 第五条 (5.5 GB の 0 で頭を学習しかけた) と同じことが黙って起きる。
    dataset_ready.py でも確かめるが、学習は長いので読み込み側でも止める。
    VDS でない h5 (data_v3 / data_v4) には何もしない。
    """
    state_key = "state_v2_bin" if "state_v2_bin" in f else ("state_u8" if "state_u8" in f else "state_bin")
    base = os.path.dirname(os.path.abspath(h5_path))
    checked_shards = set()
    for ds_name in ("target_action", state_key):
        if ds_name not in f:
            continue
        ds = f[ds_name]
        if not ds.is_virtual:
            continue
        row_stride = max(1, math.prod(ds.shape[1:]))
        for vs in ds.virtual_sources():
            name = vs.file_name
            path = name if os.path.isabs(name) else os.path.join(base, name)
            if not os.path.exists(path):
                raise SystemExit(f"★ {h5_path} の分片 {name} が無い。"
                                 "VDS はその範囲を黙って 0 で返すので読み込みを拒む")
            need = vs.vspace.get_select_npoints() // row_stride
            with h5py.File(path, "r") as g:
                if path not in checked_shards and "shard_complete" in g.attrs:
                    if int(g.attrs["shard_complete"]) != 1:
                        raise SystemExit(f"★ {h5_path} の分片 {name} は shard_complete!=1。"
                                         "書き込み途中の可能性があるため読み込みを拒む")
                    checked_shards.add(path)
                have = g[vs.dset_name].shape[0]
            if have < need:
                raise SystemExit(f"★ {h5_path} の分片 {name} は {have} 行しか無い (必要 {need})。"
                                 "読み込みを拒む")


class BatchCollate:
    """単体辞書列 / __getitems__ 一括辞書の両方を受け、必要に応じて seq_hist を切り詰める。"""

    def __init__(self, pad_id: int, align: int = 8, min_len: int = 8, trim_seq: bool = False):
        self.pad_id = int(pad_id)
        self.align = int(align)
        self.min_len = int(min_len)
        self.trim_seq = bool(trim_seq)

    def __call__(self, items):
        batch = items if isinstance(items, dict) else default_collate(items)
        if not self.trim_seq:
            return batch
        seq = batch["seq_hist"]
        non_pad = (seq != self.pad_id).any(dim=0)
        if bool(non_pad.any()):
            last_pos = int(torch.nonzero(non_pad, as_tuple=False)[-1].item()) + 1
        else:
            last_pos = self.min_len
        trim_len = min(seq.size(1), max(self.min_len, ((last_pos + self.align - 1) // self.align) * self.align))
        batch["seq_hist"] = seq[:, :trim_len].contiguous()
        return batch


def DynamicSeqCollate(pad_id: int, align: int = 8, min_len: int = 8) -> BatchCollate:
    return BatchCollate(pad_id=pad_id, align=align, min_len=min_len, trim_seq=True)


class MahjongSupervisedDataset(Dataset):
    """data_builder v3 / schema 4〜7 形式を読む"""

    _CHUNK_ROWS = 256

    def __init__(self, h5_path: str, is_train: bool = False, seed: int = 0,
                 chunk_cache_bytes: int = 256 * 1024 * 1024,
                 limit: int | None = None, precollated: bool = False):
        self.h5_path = h5_path
        self.is_train = is_train
        self.seed = seed
        self.chunk_cache_bytes = chunk_cache_bytes
        self.precollated = bool(precollated)
        self.file = None
        self.augmenter = None
        self._chunk_cache: OrderedDict | None = None
        self._chunk_cache_max = 64
        self._epoch_tensor = torch.zeros((), dtype=torch.int64).share_memory_()
        with h5py.File(h5_path, "r") as f:
            _assert_virtual_sources_present(f, h5_path)
            self._raw_length = int(f["target_action"].shape[0])
            self.length = self._raw_length
            if limit is not None:
                if limit <= 0 or limit > self.length:
                    raise ValueError(
                        f"limit={limit} は 1〜{self.length} の範囲外です ({h5_path})")
                self.length = int(limit)
            self.attrs = dict(f.attrs)
            self.has_dealin = "target_dealin_pt" in f
            self.has_outcome = "target_kyoku_outcome" in f
        supported = (4, 5, 6, 7)
        got = int(self.attrs.get("schema_version", -1))
        if got not in supported:
            raise ValueError(
                f"{h5_path} の schema_version={got} は "
                f"想定 {supported} のいずれでもありません。data_builder.py で作り直してください。"
            )
        # 【schema 6/7 = 特徴量 v2】schema 7 は 124ch ビットパック + 6ch カウント
        self.schema_version = got
        self.v2 = got in (6, 7)
        if self.v2:
            scale = np.asarray(self.attrs.get("channel_scale"), dtype=np.float32)
            if scale.shape != FV2.CHANNEL_SCALE.shape or not np.array_equal(scale, FV2.CHANNEL_SCALE):
                raise ValueError(f"{h5_path} の channel_scale が現行の feature_extractor_v2 と違う。作り直すこと")
        from models import FEATURE_ARCH
        self.arch = dict(FEATURE_ARCH["v2" if self.v2 else "v1"])

    def set_epoch(self, epoch: int) -> None:
        self._epoch_tensor.fill_(int(epoch))

    def __len__(self):
        return self.length

    def _ensure_open(self):
        if self.file is None:
            self.file = h5py.File(
                self.h5_path, "r", rdcc_nbytes=self.chunk_cache_bytes, rdcc_nslots=100003
            )
            self._chunk_cache = OrderedDict()
            worker = torch.utils.data.get_worker_info()
            wid = worker.id if worker else 0
            aug_cls = SuitPermutationAugmenterV2 if self.v2 else SuitPermutationAugmenter
            self.augmenter = aug_cls(np.random.default_rng(self.seed + wid))

    def _get_chunk(self, cid: int) -> dict[str, np.ndarray]:
        self._ensure_open()
        cached = self._chunk_cache.get(cid)
        if cached is not None:
            self._chunk_cache.move_to_end(cid)
            return cached
        f = self.file
        start = cid * self._CHUNK_ROWS
        end = min(start + self._CHUNK_ROWS, self._raw_length)
        sl = slice(start, end)
        cols = [
            "cond_vec", "seq_hist", "target_action", "legal_mask", "decision_type",
            "target_score", "target_score_final", "target_tenpai", "target_danger", "target_waits",
        ]
        if self.schema_version == 7:
            cols.extend(["state_v2_bin", "state_v2_cnt"])
        elif self.schema_version == 6:
            cols.append("state_u8")
        else:
            cols.extend(["state_bin", "state_ctx", "state_dec"])
        if self.has_dealin:
            cols.append("target_dealin_pt")
        if self.has_outcome:
            cols.append("target_kyoku_outcome")
        chunk = {k: f[k][sl] for k in cols}
        self._chunk_cache[cid] = chunk
        if len(self._chunk_cache) > self._chunk_cache_max:
            self._chunk_cache.popitem(last=False)
        return chunk

    def __getitem__(self, idx):
        self._ensure_open()
        idx = int(idx)
        cid = idx // self._CHUNK_ROWS
        off = idx - cid * self._CHUNK_ROWS
        ch = self._get_chunk(cid)
        if self.schema_version == 7:
            state_2d = torch.from_numpy(
                FV2.unpack_to_model_input_v2(ch["state_v2_bin"][off], ch["state_v2_cnt"][off])
            )
            danger = torch.from_numpy(ch["target_danger"][off].astype(np.float32) * 0.1)
            waits = torch.from_numpy(ch["target_waits"][off].astype(np.float32))
        elif self.schema_version == 6:
            state_2d = torch.from_numpy(FV2.to_model_input(ch["state_u8"][off]))
            danger = torch.from_numpy(ch["target_danger"][off].astype(np.float32))
            waits = torch.from_numpy(ch["target_waits"][off].astype(np.float32))
        else:
            state_2d = torch.from_numpy(
                unpack_state(ch["state_bin"][off], ch["state_ctx"][off], ch["state_dec"][off])
            )
            danger = torch.from_numpy(ch["target_danger"][off].astype(np.float32))
            waits = torch.from_numpy(ch["target_waits"][off].astype(np.float32))
        cond_vec = torch.from_numpy(ch["cond_vec"][off].astype(np.float32))
        seq_hist = torch.from_numpy(ch["seq_hist"][off].astype(np.int64))
        action = int(ch["target_action"][off])
        legal_mask = torch.from_numpy(ch["legal_mask"][off].astype(np.float32))
        decision_type = int(ch["decision_type"][off])
        score = torch.tensor(float(ch["target_score"][off]), dtype=torch.float32)
        score_final = torch.tensor(float(ch["target_score_final"][off]), dtype=torch.float32)
        tenpai = torch.from_numpy(ch["target_tenpai"][off].astype(np.float32))
        dealin = (torch.from_numpy(ch["target_dealin_pt"][off].astype(np.float32) * 100.0)
                  if self.has_dealin else torch.zeros(102))
        outcome = int(ch["target_kyoku_outcome"][off]) if self.has_outcome else 3

        if self.is_train:
            perm = _det_perm3(self.seed, int(self._epoch_tensor.item()), idx)
            if self.v2:
                state_2d, cond_vec, action, legal_mask, waits, danger, seq_hist, dealin = self.augmenter(
                    state_2d, cond_vec, action, legal_mask, waits, danger, seq_hist, dealin, perm=perm
                )
            else:
                state_2d, action, legal_mask, waits, danger, seq_hist, dealin = self.augmenter(
                    state_2d, action, legal_mask, waits, danger, seq_hist, dealin, perm=perm
                )

        return {
            "state_2d": state_2d,
            "cond_vec": cond_vec,
            "seq_hist": seq_hist,
            "target_action": torch.tensor(action, dtype=torch.long),
            "legal_mask": legal_mask,
            "decision_type": torch.tensor(decision_type, dtype=torch.long),
            "target_value": score,
            "target_value_final": score_final,
            "target_tenpai": tenpai,
            "target_danger": danger,
            "target_waits": waits,
            "target_dealin_pt": dealin,
            "target_kyoku_outcome": torch.tensor(outcome, dtype=torch.long),
        }

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        """チャンクキャッシュ＋一括アンパック＋一括花色置換による高速バッチ取得。"""
        self._ensure_open()
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = len(idx_arr)
        if bsz == 0:
            return default_collate([])
        cids = idx_arr // self._CHUNK_ROWS
        offs = idx_arr - cids * self._CHUNK_ROWS
        uniq_cids, inv = np.unique(cids, return_inverse=True)
        chunks = [self._get_chunk(int(c)) for c in uniq_cids]

        def gather(key: str) -> np.ndarray:
            if len(chunks) == 1:
                return chunks[0][key][offs]
            first = chunks[0][key]
            out = np.empty((bsz, *first.shape[1:]), dtype=first.dtype)
            for ui, ch in enumerate(chunks):
                sel = inv == ui
                out[sel] = ch[key][offs[sel]]
            return out

        if self.schema_version == 7:
            state_2d = torch.from_numpy(FV2.unpack_to_model_input_v2(gather("state_v2_bin"), gather("state_v2_cnt")))
            danger = torch.from_numpy(gather("target_danger").astype(np.float32) * 0.1)
            waits = torch.from_numpy(gather("target_waits").astype(np.float32))
        elif self.schema_version == 6:
            state_2d = torch.from_numpy(FV2.to_model_input(gather("state_u8")))
            danger = torch.from_numpy(gather("target_danger").astype(np.float32))
            waits = torch.from_numpy(gather("target_waits").astype(np.float32))
        else:
            sb, sc, sd = gather("state_bin"), gather("state_ctx"), gather("state_dec")
            state_2d = torch.stack([torch.from_numpy(unpack_state(sb[i], sc[i], sd[i])) for i in range(bsz)], dim=0)
            danger = torch.from_numpy(gather("target_danger").astype(np.float32))
            waits = torch.from_numpy(gather("target_waits").astype(np.float32))

        cond_vec = torch.from_numpy(np.array(gather("cond_vec"), dtype=np.float32))
        seq_hist = torch.from_numpy(gather("seq_hist").astype(np.int64))
        action = torch.from_numpy(gather("target_action").astype(np.int64))
        legal_mask = torch.from_numpy(gather("legal_mask").astype(np.float32))
        decision_type = torch.from_numpy(gather("decision_type").astype(np.int64))
        score = torch.from_numpy(np.array(gather("target_score"), dtype=np.float32))
        score_final = torch.from_numpy(np.array(gather("target_score_final"), dtype=np.float32))
        tenpai = torch.from_numpy(np.array(gather("target_tenpai"), dtype=np.float32))
        dealin = (torch.from_numpy(gather("target_dealin_pt").astype(np.float32) * 100.0)
                  if self.has_dealin else torch.zeros((bsz, 102), dtype=torch.float32))
        outcome = (torch.from_numpy(gather("target_kyoku_outcome").astype(np.int64))
                   if self.has_outcome else torch.full((bsz,), 3, dtype=torch.long))

        if self.is_train:
            perm_ids = _det_perm3_ids(self.seed, int(self._epoch_tensor.item()), idx_arr)
            for pid in range(1, 6):
                sel_np = np.nonzero(perm_ids == pid)[0]
                if sel_np.size == 0:
                    continue
                perm = _SUIT_PERMS[pid]
                forward, inverse = suit_permutation_tables(perm)
                perm_t = torch.from_numpy(perm)
                fwd_t = torch.from_numpy(forward)
                inv_t = torch.from_numpy(inverse)
                sel = torch.from_numpy(sel_np)

                state_2d[sel, :, :3, :] = state_2d[sel][:, :, perm_t, :]
                if self.v2:
                    orig_cv = cond_vec[sel]
                    for o in SuitPermutationAugmenterV2.COND_SUIT_FRAC:
                        cond_vec[sel, o : o + 3] = orig_cv[:, o + perm_t]
                else:
                    base = SuitPermutationAugmenter.RED_CHANNEL_BASE
                    red = state_2d[sel, base : base + 3].clone()
                    for old_suit in range(3):
                        new_suit = int(inverse[old_suit * 9]) // 9
                        state_2d[sel, base + new_suit] = red[:, old_suit]

                act_s = action[sel]
                is_reg = act_s < 34
                is_red = (act_s >= 34) & (act_s < 37)
                if bool(is_reg.any()):
                    act_s[is_reg] = inv_t[act_s[is_reg]]
                if bool(is_red.any()):
                    act_s[is_red] = 34 + torch.div(inv_t[(act_s[is_red] - 34) * 9 + 4], 9, rounding_mode="floor")
                action[sel] = act_s

                orig_lm = legal_mask[sel]
                lm_new = orig_lm.clone()
                lm_new[:, :34] = orig_lm[:, fwd_t]
                red_src = torch.tensor([34 + int(forward[s * 9]) // 9 for s in range(3)], dtype=torch.long)
                lm_new[:, 34:37] = orig_lm[:, red_src]
                legal_mask[sel] = lm_new

                waits[sel] = waits[sel].view(-1, 3, 34)[:, :, fwd_t].reshape(-1, 102)
                danger[sel] = danger[sel].view(-1, 3, 34)[:, :, fwd_t].reshape(-1, 102)
                dealin[sel] = dealin[sel].view(-1, 3, 34)[:, :, fwd_t].reshape(-1, 102)

                t = seq_hist[sel]
                if self.v2:
                    new_seq = t.clone()
                    disc = t < 272
                    call = (t >= 272) & (t < 952)
                    dora = (t >= 956) & (t < 990)
                    if bool(disc.any()):
                        td = t[disc]
                        new_seq[disc] = inv_t[torch.div(td, 8, rounding_mode="floor")] * 8 + td % 8
                    if bool(call.any()):
                        x = t[call] - 272
                        rest = x % 136
                        new_seq[call] = (272 + torch.div(x, 136, rounding_mode="floor") * 136
                                         + inv_t[torch.div(rest, 4, rounding_mode="floor")] * 4 + rest % 4)
                    if bool(dora.any()):
                        new_seq[dora] = 956 + inv_t[t[dora] - 956]
                    seq_hist[sel] = new_seq
                else:
                    pad = t == SEQ_PAD_TOKEN
                    tile_ids = torch.div(t, 8, rounding_mode="floor").clamp(0, 33)
                    rest = t - tile_ids * 8
                    seq_hist[sel] = torch.where(pad, t, inv_t[tile_ids] * 8 + rest)

        batch = {
            "state_2d": state_2d,
            "cond_vec": cond_vec,
            "seq_hist": seq_hist,
            "target_action": action,
            "legal_mask": legal_mask,
            "decision_type": decision_type,
            "target_value": score,
            "target_value_final": score_final,
            "target_tenpai": tenpai,
            "target_danger": danger,
            "target_waits": waits,
            "target_dealin_pt": dealin,
            "target_kyoku_outcome": outcome,
        }
        if self.precollated:
            return batch
        return [{k: v[i] for k, v in batch.items()} for i in range(bsz)]


class ChunkBlockResumableSampler(Sampler[int]):
    """HDF5 チャンクキャッシュと多様性を両立し、低メモリかつ高速再開可能なサンプラ。

    256 行チャンク単位で決定的にシャッフルし、group_chunks (既定 32) チャンクずつ
    まとめたブロック (最大 8,192 行) の内部を行シャッフルして返す。
    6.36 億行でも保持配列はチャンク数 (約 248 万 int32 = 10 MB) だけで済み、
    skip 指定時も通過済みブロックを展開せずにスキップできる。
    """

    def __init__(self, n: int, seed: int, epoch: int = 0, skip: int = 0,
                 chunk_rows: int = 256, group_chunks: int = 32):
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.skip = max(0, min(int(skip), self.n))
        self.chunk_rows = int(chunk_rows)
        self.group_chunks = int(group_chunks)

    def set_position(self, epoch: int, skip: int = 0) -> None:
        self.epoch = int(epoch)
        self.skip = max(0, min(int(skip), self.n))

    def __iter__(self):
        if self.n <= 0 or self.skip >= self.n:
            return
        n_chunks = (self.n + self.chunk_rows - 1) // self.chunk_rows
        last_cid = n_chunks - 1
        last_len = self.n - last_cid * self.chunk_rows
        chunk_order = np.arange(n_chunks, dtype=np.int32)
        np.random.default_rng([self.seed, self.epoch]).shuffle(chunk_order)

        cum = 0
        for blk_idx, blk_start in enumerate(range(0, n_chunks, self.group_chunks)):
            blk_chunks = chunk_order[blk_start : blk_start + self.group_chunks]
            has_last = bool((blk_chunks == last_cid).any())
            blk_count = len(blk_chunks) * self.chunk_rows - (self.chunk_rows - last_len if has_last else 0)
            if cum + blk_count <= self.skip:
                cum += blk_count
                continue
            parts = [
                np.arange(
                    int(cid) * self.chunk_rows,
                    int(cid) * self.chunk_rows + (last_len if int(cid) == last_cid else self.chunk_rows),
                    dtype=np.int64,
                )
                for cid in blk_chunks
            ]
            rows = np.concatenate(parts) if len(parts) > 1 else parts[0]
            np.random.default_rng([self.seed, self.epoch, blk_idx]).shuffle(rows)
            if cum < self.skip:
                rows = rows[self.skip - cum :]
            cum += blk_count
            for idx in rows:
                yield int(idx)

    def __len__(self) -> int:
        return max(0, self.n - self.skip)


class ResumableRandomSampler(Sampler[int]):
    """再開しても続きから読むシャッフル。

    【なぜ必要か — 2026-08-23 に実害が出た】
    以前は DataLoader(shuffle=True) を使っていた。この場合の順列は
    torch のグローバル RNG から引かれるが、この学習器は起動時に
    torch.manual_seed(20260818) で固定シードを設定している。つまり

        「プロセスを起動し直すと、毎回まったく同じ順列が、毎回先頭から始まる」

    再開は step とモデルだけを復元し、データの読み位置は復元しない。
    そのため落ちて再起動するたびに **同じ先頭部分を何度も学習し直していた**。
    実測: step 102,000 -> 104,000 の区間で 7 回再起動した結果
        train_loss 1.0665 -> 0.9893 -> 0.8746 (先頭部分を暗記した)
        val_loss   1.0500 -> 1.0612 -> 1.1152 (汎化は悪化した)
    step カウンタだけは進むので、ログ上は前進しているように見える。
    落ちる頻度が低いうちは順列の奥まで進めるので目立たなかったが、
    短い間隔で落ち続けると先頭だけを繰り返す状態に陥る。

    【設計】
      * 順列は (seed, epoch) だけで決まる。プロセスを跨いでも再現する
      * skip で消費済みの先頭を飛ばす。これで「続きから」が成立する
      * epoch ごとに順列は変わる (SeedSequence に epoch を混ぜている)

    メモリについて: torch の RandomSampler は
    `yield from torch.randperm(n).tolist()` で、1 億要素の Python list
    (約 4GB) を作る。ここでは int32 の numpy 配列 (約 420MB) のまま
    1 要素ずつ返すので、むしろ軽い。
    """

    def __init__(self, n: int, seed: int, epoch: int = 0, skip: int = 0):
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.skip = int(skip)

    def set_position(self, epoch: int, skip: int = 0) -> None:
        """次の __iter__ が使う順列 (epoch) と開始位置 (skip) を決める。"""
        self.epoch = int(epoch)
        self.skip = max(0, min(int(skip), self.n))

    def __iter__(self):
        # int64 の permutation を作ってから astype すると一瞬 1.2GB 使うので、
        # 最初から int32 の配列を shuffle する。
        perm = np.arange(self.n, dtype=np.int32)
        np.random.default_rng([self.seed, self.epoch]).shuffle(perm)
        for idx in perm[self.skip:]:
            yield int(idx)

    def __len__(self) -> int:
        return max(0, self.n - self.skip)


# ==========================================
# 3. 指標
# ==========================================
class MetricAccumulator:
    """ヘッドごとの検証指標を貯める (旧版は total loss しか見ていなかった)"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.top1 = 0
        self.top3 = 0
        self.by_decision = {0: [0, 0], 1: [0, 0], 2: [0, 0]}  # [correct, count]
        self.value_abs = 0.0
        self.tenpai_correct = 0
        self.tenpai_n = 0
        self.waits_tp = 0
        self.waits_pred = 0
        self.waits_true = 0

    def update(self, logits, target, decision_type, value_pred, value_true, tenpai_logit,
               tenpai_true, waits_logit, waits_true):
        n = target.numel()
        self.n += n
        top3 = logits.topk(min(3, logits.size(-1)), dim=-1).indices
        hit1 = top3[:, 0] == target
        self.top1 += int(hit1.sum())
        self.top3 += int((top3 == target.unsqueeze(1)).any(dim=1).sum())
        for dtype in (0, 1, 2):
            sel = decision_type == dtype
            if bool(sel.any()):
                self.by_decision[dtype][0] += int(hit1[sel].sum())
                self.by_decision[dtype][1] += int(sel.sum())
        self.value_abs += float((value_pred - value_true).abs().sum())

        tenpai_pred = (torch.sigmoid(tenpai_logit) > 0.5).float()
        self.tenpai_correct += int((tenpai_pred == tenpai_true).sum())
        self.tenpai_n += tenpai_true.numel()

        waits_pred = (torch.sigmoid(waits_logit) > 0.5).float()
        self.waits_tp += int(((waits_pred == 1) & (waits_true == 1)).sum())
        self.waits_pred += int((waits_pred == 1).sum())
        self.waits_true += int((waits_true == 1).sum())

    def summary(self) -> dict:
        n = max(1, self.n)
        precision = self.waits_tp / max(1, self.waits_pred)
        recall = self.waits_tp / max(1, self.waits_true)
        return {
            "top1": self.top1 / n,
            "top3": self.top3 / n,
            "acc_discard": self.by_decision[0][0] / max(1, self.by_decision[0][1]),
            "acc_response": self.by_decision[1][0] / max(1, self.by_decision[1][1]),
            "acc_riichi": self.by_decision[2][0] / max(1, self.by_decision[2][1]),
            "value_mae": self.value_abs / n,
            "tenpai_acc": self.tenpai_correct / max(1, self.tenpai_n),
            "waits_precision": precision,
            "waits_recall": recall,
            "waits_f1": 2 * precision * recall / max(1e-8, precision + recall),
        }


def plot_training_history(history, out_path="training_curve_sl_v3.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, history["train_loss"], "b-", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-", label="Val Loss")
    axes[0].set_title("Total loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)
    for key in ("top1", "acc_discard", "acc_response", "acc_riichi"):
        axes[1].plot(epochs, [m[key] for m in history["val_metrics"]], label=key)
    axes[1].set_title("Validation accuracy by decision type")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f" -> [Info] 訓練グラフを保存しました: {out_path}")


# ==========================================
# 4. 訓練ループ
# ==========================================
def masked_cross_entropy(logits, legal_mask, target, label_smoothing=0.0, sample_weight=None):
    """
    合法手だけを台とする交差エントロピー。

    【重要】F.cross_entropy(masked, target, label_smoothing=eps) をそのまま使ってはいけない。
    スムージングは **全 54 クラス** に eps/54 の重みを配るが、非合法クラスの
    log 確率は -1e9 なので損失が eps * 1e9 ≈ 2e7 に爆発する (実測 1.69e7)。
    スムージングの台も合法手に限定する。
    """
    masked = logits + (1.0 - legal_mask) * -1e9
    log_probs = F.log_softmax(masked, dim=-1)
    n_legal = legal_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

    # F.one_hot は DirectML の scatter 制約に引っかかるので比較で作る
    classes = torch.arange(logits.size(-1), device=logits.device).unsqueeze(0)
    target_dist = (target.unsqueeze(1) == classes).to(log_probs.dtype)
    if torch.is_tensor(label_smoothing):
        eps = label_smoothing.to(log_probs.dtype).reshape(-1, 1)
        target_dist = (1.0 - eps) * target_dist + eps * legal_mask / n_legal
    elif label_smoothing > 0.0:
        target_dist = (1.0 - label_smoothing) * target_dist + label_smoothing * legal_mask / n_legal

    per_sample = -(target_dist * log_probs * legal_mask).sum(dim=-1)
    if sample_weight is None:
        return per_sample.mean(), masked
    # 【重み付きにする理由 2026-08-31 / 第二十九章 第 1 項】
    # 学習データの構成は 打牌 75.7% / 応答 21.2% / 立直 3.06% (大明槓は 0.009%)。
    # 単純平均だと、麻雀で 1 回の影響が最も大きい立直の判断が
    # 勾配の 3% しか受け取らない。
    #
    # **ただし均等化 (1/頻度、立直に 24.7 倍) は行き過ぎである。**
    # 第六段で推論時の riichi bias を掃いたところ、+2 (より立直する) は -0.0194 で
    # 協議の効果量の門 0.02 に届かず、-2 は +0.0900 と大きく悪化した。
    # これは **SL の立直判断が既にほぼ最適点にある** ことを意味する。
    # 未学習の頭を重みで直す、という筋書きはここでは成り立たない
    # (第十三段の pos_weight も E - A = +0.0007 で無効だった)。
    # だから既定は 1,1,1 (従来と 1 ビットも変わらない) とし、
    # 変えるときも控えめな値に留める。
    #
    # 分母を重みの和にするので、重みを全体に定数倍しても損失の尺度は変わらない
    # (学習率と交絡させないため)。
    w = sample_weight.to(per_sample.dtype)
    return (per_sample * w).sum() / w.sum().clamp(min=1e-6), masked


def train_supervised_multitask(
    data_dir="data_v4",
    epochs=20,
    batch_size=256,
    accumulation_steps=4,
    lr=1e-4,
    patience=20,
    num_workers=6,
    val_interval=4000,
    val_samples=60000,
    lambda_policy=1.0,
    lambda_value=0.5,
    lambda_tenpai=0.3,
    lambda_danger=0.3,
    lambda_waits=1.0,
    lambda_dealin=0.0,
    lambda_outcome=0.0,
    label_smoothing=0.02,
    final_value_weight=0.5,
    seed=20260818,
    init_seed=None,
    tag="",
    max_steps=None,
    no_warmup=False,
    ckpt_minutes=10.0,
    stop_file="sl_stop.flag",
    dropout=0.30,
    value_classes=1,
    decision_weights=None,
    spatial_heads=False,
    train_limit=None,
    arch="legacy",
    sampler="chunk",
    ckpt_metric="policy",
    clean_aux_loss=False,
):
    # 【第二十九章 第 5 項】dropout を下げる根拠:
    # 105.7M サンプルに対して 39M パラメータは **欠適合の側**であって過適合ではない。
    # さらに 0.30 の dropout は RL 側の KL の基準値を 0 でなくしてしまい
    # (実測 0.14〜0.32)、あちらの診断すべてに雑音を足していた。
    # この計画の律速は測定なので、計器を汚す設定はそれ自体が損である。
    # 既定は 0.30 のまま (過去の再現性)。再学習では --dropout 0.05 を渡す。
    _PLACEMENT = torch.tensor(PLACEMENT_POINTS, dtype=torch.float32)
    if decision_weights is not None and not torch.is_tensor(decision_weights):
        decision_weights = torch.tensor(list(decision_weights), dtype=torch.float32)
    # tag を付けると成果物のファイル名がすべて分岐する。
    # 切り分け実験を本番の学習状態に混ぜない (再開もしない / 上書きもしない) ための仕組み。
    suffix = f"_{tag}" if tag else ""
    path_base = f"smart_mahjong_base_policy_v3{suffix}.pth"
    path_frozen = f"sl_baseline_frozen{suffix}.pth"
    path_metrics = f"sl_metrics_v3{suffix}.json"
    path_resume = f"sl_train_state{suffix}.pth"
    path_history = f"sl_history{suffix}.csv"
    path_curve = f"training_curve_sl_v3{suffix}.png"

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch_directml.is_available():
        device = torch_directml.device()
        print(f"訓練デバイス (Device): DirectML - {torch_directml.device_name(0)}")
    else:
        device = torch.device("cpu")
        print("訓練デバイス (Device): CPU")

    train_ds = MahjongSupervisedDataset(
        os.path.join(data_dir, "train_dataset.h5"), is_train=True, seed=seed,
        limit=train_limit, precollated=True,
    )
    val_ds = MahjongSupervisedDataset(
        os.path.join(data_dir, "val_dataset.h5"), is_train=False, precollated=True,
    )
    if arch == "v2_modern" and not train_ds.v2:
        raise ValueError("--arch v2_modern には特徴量 v2 (schema 6/7) のデータセットが必要です")
    if train_limit:
        with h5py.File(os.path.join(data_dir, "train_dataset.h5"), "r") as _f:
            _full = _f["target_action"].shape[0]
        print(f"★ train を先頭 {len(train_ds):,} 行に制限 (全体 {_full:,} の "
              f"{len(train_ds)/_full:.1%})")
    print(f"データセット: train={len(train_ds):,} / val={len(val_ds):,} (schema={train_ds.schema_version})")
    print(f"  feature_version={train_ds.attrs.get('feature_version')} "
          f"builder={str(train_ds.attrs.get('builder_git_hash'))[:8]}")

    use_seq_trim = arch in ("v2_fast", "v2_modern")
    collate_fn = BatchCollate(train_ds.arch["seq_vocab"] - 1, trim_seq=use_seq_trim)

    if sampler == "chunk":
        train_sampler = ChunkBlockResumableSampler(len(train_ds), seed=seed)
    else:
        train_sampler = ResumableRandomSampler(len(train_ds), seed=seed)
    drop_last = len(train_ds) >= batch_size
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0, drop_last=drop_last,
        collate_fn=collate_fn,
    )
    # 検証はチャンク単位 (256 行) で検証集合全体から等間隔に抽出し、季節/分片の偏りを防ぐ
    val_n = min(int(val_samples), len(val_ds))
    if val_n >= len(val_ds):
        val_loader_ds = val_ds
    else:
        blk = 256
        n_blks = max(1, (val_n + blk - 1) // blk)
        stride = max(blk, len(val_ds) // n_blks)
        val_indices = []
        for b_idx in range(n_blks):
            st = b_idx * stride
            if st >= len(val_ds):
                break
            val_indices.extend(range(st, min(st + blk, len(val_ds))))
            if len(val_indices) >= val_n:
                break
        val_loader_ds = Subset(val_ds, val_indices[:val_n])
    val_loader = DataLoader(
        val_loader_ds, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=True, collate_fn=collate_fn,
    )

    # 入力の形 (通道・条件次元・系列の語彙と長さ) はデータセットの版から決める。v1 なら従来と同じ値
    print(f"  入力の構成: {train_ds.arch}  arch={arch}  sampler={sampler}  clean_aux_loss={clean_aux_loss}")
    if init_seed is not None:
        # 【--init-seed 2026-09-17】重みの初期値だけを変える (取り出す順・増広の置換は seed のまま)。
        # 第二十九段で「同じ局面列・違う初期値」の腕を作り、初期値の揺れの物差しにする。
        # 既定の None では何もしない (従来と 1 ビットも変わらない)
        print(f"  重みの初期値の種: {init_seed}")
        torch.manual_seed(int(init_seed))
    if arch == "v2_modern":
        model = build_model_from_config({
            "arch_kind": "v2_modern",
            **train_ds.arch,
            "num_blocks": 12,
            "dropout_p": dropout,
            "value_classes": value_classes,
            "dealin_head": bool(lambda_dealin),
            "outcome_head": bool(lambda_outcome),
            "seq_masked": True,
        }).to(device)
    elif arch == "v2_fast":
        model = SmartMahjongMultiTaskNet(
            **train_ds.arch, num_blocks=18, dropout_p=dropout,
            value_classes=value_classes, spatial_heads=True,
            dealin_head=bool(lambda_dealin), outcome_head=bool(lambda_outcome),
            seq_masked=True, seq_dropout_p=0.0,
        ).to(device)
    else:
        model = SmartMahjongMultiTaskNet(
            **train_ds.arch, num_blocks=18, dropout_p=dropout,
            value_classes=value_classes, spatial_heads=spatial_heads,
            dealin_head=bool(lambda_dealin), outcome_head=bool(lambda_outcome),
        ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"モデル: arch={arch} ({n_params/1e6:.2f}M) / dropout={dropout} / 価値ヘッド={value_classes} way"
          + (" (順位分布)" if value_classes > 1 else " (スカラー回帰)"))
    if value_classes > 1:
        print("  ★ value_mae の基準が変わります: 混合 (0.5*局収支 + 0.5*ウマ) -> ウマのみ。"
              "\n    過去の実行の value_mae とは直接比べられません。")
    if decision_weights is not None:
        print(f"決定種別の損失重み: 打牌 {decision_weights[0]:.2f} / "
              f"応答 {decision_weights[1]:.2f} / 立直 {decision_weights[2]:.2f}")

    _NO_DECAY_KEYWORDS = (
        "embedding", "pos_embedding", "recency_emb", "rank_emb",
        "honor_emb", "global_queries", "same_suit_bias", "norm", "bn",
    )
    decay_params, no_decay_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = pname.lower()
        if param.ndim >= 2 and not any(k in lname for k in _NO_DECAY_KEYWORDS):
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    optimizer = DirectMLSafeAdamW(
        [
            {"params": decay_params, "weight_decay": 1e-2},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        weight_decay=1e-2,
    )

    # スケジューラは「optimizer 更新 (step // accumulation_steps)」ごとに進める
    sched_steps = max(1, len(train_loader) * epochs)
    if max_steps:
        sched_steps = min(sched_steps, int(max_steps))
    opt_steps_total = max(2, sched_steps // max(1, accumulation_steps))
    warmup_opt = max(1, opt_steps_total // 20)
    if no_warmup:
        # 切り分け用: 学習率を lr のまま固定する (warmup も cosine もかけない)
        scheduler = LambdaLR(optimizer, lr_lambda=lambda _step: 1.0)
    else:
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(optimizer, start_factor=0.01, total_iters=warmup_opt),
                CosineAnnealingLR(optimizer, T_max=max(1, opt_steps_total - warmup_opt), eta_min=1e-6),
            ],
            milestones=[warmup_opt],
        )

    # t_waits の正例率は実測 0.76%。そのままでは全て 0 と予測するのが最適解になる。
    # t_waits の正例率は実測 0.76%。重み無しでは「全て 0」と答えるのが最適解になる。
    waits_pos_weight = 20.0
    # 【重大】nn.SmoothL1Loss は DirectML では使えない。和に加えるだけで
    # (係数が 0.0 であっても) 同じグラフ内の全ての勾配が 1/6600 に潰れる。
    # 詳細と実測値は models.directml_safe_huber の docstring を参照。
    huber_beta = 0.5

    best_val = float("inf")
    stall = 0
    history = {"train_loss": [], "val_loss": [], "val_metrics": []}

    # ------------------------------------------------------------------
    # いつでも止めて、続きから再開できるようにする (2026-08-31)
    #
    # 【なぜ要るか】この学習は 152 時間かかる。従来は落ちたときのために
    # 検証のたび (既定 4,000 バッチごと) にしか状態を書いていなかった。
    # 実測の 192 サンプル/秒・バッチ 256 だと 4,000 バッチは約 1.5 時間で、
    # **止めたい時に止めると最大 1.5 時間ぶんが消える**。
    # 途中で電源を使いたい、別の実験を挟みたい、というのは日常的に起きるので、
    # 止めるのが高く付くと「止めない」という間違った判断に傾く。
    #
    # 3 つの経路を用意する。どれも **同じ save_resume_state を通る**:
    #   1. 目印ファイル (既定 sl_stop.flag) を作る -> 次の確認点で保存して終了
    #      別の端末から `touch sl_stop.flag` でよいので、遠隔からでも止められる
    #   2. Ctrl+C            -> 同じ扱い。握り潰さずに 1 回で確実に止める
    #   3. 時間による定期保存 -> 既定 10 分ごと。異常終了しても失うのは 10 分まで
    #
    # 【保存するもの】従来の model / optimizer / scheduler / step / epoch /
    # best_val / stall に加えて、**history と乱数の状態**も入れる。
    # history が無いと再開後の学習曲線が途中から始まってしまい、
    # 乱数が無いと増広の系列がずれて再開が厳密に連続でなくなる。
    # 古い形式のチェックポイントからも読めるよう、読む側は全部 .get で拾う。
    _stop_requested = {"flag": False, "why": ""}

    def _on_sigint(signum, _frame):
        # 2 回目は既定の動作に戻す。保存が固まったときに
        # 二度と抜けられない、という状態を作らないため。
        try:
            signal.signal(signum, signal.SIG_DFL)
        except (ValueError, OSError):
            pass
        name = signal.Signals(signum).name
        _stop_requested["flag"] = True
        _stop_requested["why"] = name
        print(f"\n -> [Pause] {name} を受け取りました。次の確認点で保存して終了します。"
              "\n    (もう一度押すと保存せずに即座に落ちます)")

    # SIGBREAK は Windows の Ctrl+Break。SIGINT (Ctrl+C) と同じ扱いにする。
    # 【なぜ両方に付けるか】Windows では CTRL_C_EVENT を特定のプロセスにだけ
    # 送るのが難しく (同じコンソールを共有する全プロセスに飛ぶ)、
    # CTRL_BREAK_EVENT ならプロセスグループを指定して送れる。
    # つまり **SIGBREAK 側だけが自動試験で検証できる**。実装は共通なので、
    # そちらが通れば Ctrl+C 側も同じ経路を通る。
    for _sig in ("SIGINT", "SIGBREAK"):
        if hasattr(signal, _sig):
            try:
                signal.signal(getattr(signal, _sig), _on_sigint)
            except (ValueError, OSError):
                pass      # 主スレッド以外では設定できない。その場合は目印ファイルを使う

    def should_stop() -> str:
        """止める理由を返す。止めないなら空文字。"""
        if _stop_requested["flag"]:
            return _stop_requested["why"]
        if stop_file and os.path.exists(stop_file):
            return f"目印ファイル {stop_file}"
        return ""

    def save_resume_state(step, epoch, best_val, stall) -> None:
        atomic_save(
            {
                "step": step,
                "epoch": epoch,
                "best_val": best_val,
                "stall": stall,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "torch_rng": torch.get_rng_state(),
                "numpy_rng": np.random.get_state(),
            },
            path_resume,
        )

    def compute_losses(batch, need_outputs: bool = False):
        state_2d = batch["state_2d"].to(device)
        cond_vec = batch["cond_vec"].to(device)
        seq_hist = batch["seq_hist"].to(device)
        target = batch["target_action"].to(device)
        legal = batch["legal_mask"].to(device)
        # 【重要】価値目標。局収支 (稠密だが局所的) と終局順位点 (本来の目的関数) の混合。
        # 局収支だけだとオーラスの着順打法が原理的に学習できない。
        value_true = (
            (1.0 - final_value_weight) * batch["target_value"].to(device)
            + final_value_weight * batch["target_value_final"].to(device)
        )
        tenpai_true = batch["target_tenpai"].to(device)
        danger_true = batch["target_danger"].to(device)
        waits_true = batch["target_waits"].to(device)

        out = model(state_2d, cond_vec, seq_hist, rl_mode=False,
                    want_dealin=bool(lambda_dealin or lambda_outcome))
        logits, value, tenpai, danger, waits = out[:5]
        dec = batch["decision_type"].to(device)
        sw = None
        if decision_weights is not None:
            sw = decision_weights.to(device)[dec.clamp(0, len(decision_weights) - 1)]
        if clean_aux_loss and label_smoothing > 0.0:
            win_legal = (legal[:, A.RON] > 0.5) | (legal[:, A.TSUMO] > 0.5)
            smooth_arg = torch.where(
                win_legal.unsqueeze(1),
                torch.zeros((legal.size(0), 1), device=legal.device, dtype=logits.dtype),
                torch.full((legal.size(0), 1), float(label_smoothing), device=legal.device, dtype=logits.dtype),
            )
        else:
            smooth_arg = label_smoothing
        loss_policy, masked_logits = masked_cross_entropy(
            logits, legal, target, label_smoothing=smooth_arg, sample_weight=sw
        )
        # 重み 0 の項は計算グラフに載せない (勾配はどうせ 0 なので、単純に無駄)。
        # 切り分け実験で補助頭だけを止めたいときにも使う。
        zero = torch.zeros((), device=logits.device)
        if not lambda_value:
            loss_value = zero
        elif model.value_classes == 1:
            loss_value = directml_safe_huber(value.squeeze(-1), value_true, huber_beta)
        else:
            # 【第 5 項】順位 4 分類。目標は target_score_final に入っているウマ
            # (1.2 / 0.3 / -0.1 / -1.8) で、4 つの離散値なので順位が厳密に復元できる。
            # 局収支 (target_value) は捨てる: オラクルでも explained variance +0.003 しか
            # 無く、本質的に予測できない量に容量と勾配を使っていた。
            rank_true = (batch["target_value_final"].to(device).reshape(-1, 1)
                         - _PLACEMENT.to(device).reshape(1, -1)).abs().argmin(dim=-1)
            loss_value = F.cross_entropy(value.float(), rank_true)

        if clean_aux_loss:
            bs = state_2d.size(0)
            tenpai_34 = tenpai_true.unsqueeze(-1).expand(-1, -1, 34).reshape(bs, 102)
            loss_tenpai = (directml_safe_stable_bce(tenpai, tenpai_true)
                           if lambda_tenpai else zero)
            if lambda_danger:
                if state_2d.size(1) == 130:
                    s34 = state_2d.reshape(bs, 130, 36)[:, :, :34]
                    opp_S = torch.stack([
                        s34[:, 103:106].sum(dim=1) > 0.5,
                        s34[:, 109:112].sum(dim=1) > 0.5,
                        s34[:, 115:118].sum(dim=1) > 0.5,
                    ], dim=1).reshape(bs, 102)
                    danger_w = torch.where(
                        opp_S,
                        torch.full_like(tenpai_34, 0.05),
                        0.15 + 0.85 * tenpai_34,
                    )
                else:
                    danger_w = 0.15 + 0.85 * tenpai_34
                loss_danger = directml_safe_stable_bce(danger, danger_true, pos_weight=8.0, mask=danger_w)
            else:
                loss_danger = zero
            if lambda_waits:
                waits_w = 0.10 + 0.90 * tenpai_34
                loss_waits = directml_safe_stable_bce(waits, waits_true, pos_weight=12.0, mask=waits_w)
            else:
                loss_waits = zero
            if lambda_dealin:
                dealin_true = torch.log1p(batch["target_dealin_pt"].to(device) / 1000.0)
                dealin_w = torch.where(dealin_true > 0, torch.ones_like(dealin_true), torch.full_like(dealin_true, 0.05))
                loss_dealin = directml_safe_huber(out[5], dealin_true, huber_beta, mask=dealin_w)
            else:
                loss_dealin = zero
        else:
            loss_tenpai = (directml_safe_bce_with_logits(tenpai, tenpai_true)
                           if lambda_tenpai else zero)
            loss_danger = (directml_safe_bce_with_logits(danger, danger_true)
                           if lambda_danger else zero)
            loss_waits = (directml_safe_weighted_bce(waits, waits_true, waits_pos_weight)
                          if lambda_waits else zero)
            if lambda_dealin:
                dealin_true = torch.log1p(batch["target_dealin_pt"].to(device) / 1000.0)
                loss_dealin = directml_safe_huber(out[5], dealin_true, huber_beta)
            else:
                loss_dealin = zero

        # 【第 5 項】局の結末 4 分類。局収支と違って予測できる量で、
        # しかも押し引きに直接効く。
        if lambda_outcome:
            loss_outcome = F.cross_entropy(
                out[-1].float(), batch["target_kyoku_outcome"].to(device))
        else:
            loss_outcome = zero
        total = lambda_policy * loss_policy
        for _w, _l in ((lambda_value, loss_value), (lambda_tenpai, loss_tenpai),
                       (lambda_danger, loss_danger), (lambda_waits, loss_waits),
                       (lambda_dealin, loss_dealin), (lambda_outcome, loss_outcome)):
            if _w:
                total = total + _w * _l
        parts_t = {
            "policy": loss_policy.detach(),
            "value": loss_value.detach(),
            "tenpai": loss_tenpai.detach(),
            "danger": loss_danger.detach(),
            "waits": loss_waits.detach(),
            "dealin": loss_dealin.detach(),
            "outcome": loss_outcome.detach(),
        }
        outputs = None
        if need_outputs:
            value_scalar = model.expected_placement(value).squeeze(-1)
            value_ref = (batch["target_value_final"].to(device) if model.value_classes > 1
                         else value_true)
            outputs = (masked_logits, target, value_scalar, value_ref, tenpai, tenpai_true, waits, waits_true)
        return total, parts_t, outputs, logits.detach()

    # ------------------------------------------------------------------
    # ステップ基準の学習ループ
    #
    # 【なぜエポック単位ではダメか】
    # 牌譜 18 万局のデータセットは 1 億サンプルある。実測スループット 927 サンプル/秒
    # では 1 エポックに 32 時間かかるため、エポック単位で検証・保存していると
    #   * 「最良モデル」が 32 時間に 1 回しか保存されない (途中で落ちたら全部消える)
    #   * 早期終了の判断が数日単位でしか効かない
    #   * 検証セット 588 万件を全部流すと、それだけで 1 時間以上かかる
    # という状態になる。検証は一定ステップごとに、検証セットの一部で行う。
    # ------------------------------------------------------------------
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    # 【注意】--max-samples はエポック数を逆算するためだけに使われるので、
    # データセットより小さい値を渡しても max(1, ...) で 1 エポック = 全件になる。
    # 短い切り分け実験をしたいときは max_steps で実際に打ち切る。
    if max_steps:
        total_steps = min(total_steps, int(max_steps))
    print(f"1 エポック = {steps_per_epoch:,} ステップ  総ステップ = {total_steps:,}")
    print(f"検証間隔 = {val_interval:,} ステップ  検証サンプル = {val_samples:,} 件")
    # 【注意】patience は「検証何回ぶん」であって「エポック何回ぶん」ではない。
    # 検証をエポック単位からステップ単位に変えたとき、patience=4 のままだと
    # 「4 エポック (127 時間) 改善なし」が「4 検証 (2.5 時間) 改善なし」に化け、
    # ノイズで誤って早期終了してしまう。
    print(f"早期終了 = 検証 {patience} 回連続で改善なし "
          f"(= 約 {patience * val_interval * batch_size / 927 / 3600:.1f} 時間ぶん)")

    step = 0
    start_epoch = 0
    stop = False
    optimizer.zero_grad()

    # --- 中断からの再開 -------------------------------------------------
    # 数日かかる学習なので、落ちたときに最初からやり直しにならないようにする。
    if os.path.exists(path_resume):
        try:
            state = torch.load(path_resume, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            step = int(state["step"])
            start_epoch = int(state.get("epoch", 0))
            best_val = float(state.get("best_val", float("inf")))
            stall = int(state.get("stall", 0))
            # 【2026-08-31 追加】履歴と乱数も戻す。無い場合 (古い形式) は黙って飛ばす。
            # 履歴を戻さないと、再開のたびに学習曲線が途中から始まってしまう。
            if isinstance(state.get("history"), dict) and state["history"].get("train_loss"):
                history = state["history"]
                print(f" -> [Resume] 学習曲線の履歴 {len(history['train_loss'])} 点を引き継ぎます")
            if state.get("torch_rng") is not None:
                try:
                    torch.set_rng_state(state["torch_rng"].cpu().to(torch.uint8))
                    np.random.set_state(state["numpy_rng"])
                except Exception as exc:
                    print(f" -> [Warn] 乱数の状態を戻せませんでした ({type(exc).__name__})。"
                          "増広の系列だけがずれます。学習そのものには影響しません。")
            print(
                f" -> [Resume] {path_resume} から再開します "
                f"(step={step:,}, best_val={best_val:.4f})"
            )
            # 【追加 2026-08-26】重みファイルと best_val の食い違いを直す。
            # 保存順は path_base -> path_frozen -> path_metrics -> path_resume。
            # 途中で落ちると「重みは新しいのに best_val は古い」状態になり、
            # 次にもっと悪い値が出たときに良い重みを上書きしてしまう。
            # 実際に起きた (step 278,000、val=0.99589 の重みに対し best_val は 0.9963)。
            # path_metrics は path_base と一緒に書かれるので、そこに真値がある。
            if os.path.exists(path_metrics):
                try:
                    with open(path_metrics, encoding="utf-8") as fh:
                        _mjson = json.load(fh)
                    _mkey = "val_policy_loss" if ckpt_metric == "policy" else "val_loss"
                    disk_best = float(_mjson.get(_mkey, _mjson["val_loss"]))
                    if disk_best < best_val:
                        print(f" -> [Resume] 重みファイルのほうが良いので best_val を "
                              f"{best_val:.4f} -> {disk_best:.4f} に合わせます")
                        best_val = disk_best
                except Exception:
                    pass
        except Exception as exc:
            # 【重大 2026-08-26】ここで黙って最初からやり直してはいけない。
            # best_val は inf に初期化され、それを上書きする行は上の try の中にある。
            # 読み込みに失敗すると best_val は inf のまま step=0 で走り出し、
            # 最初の検証 (乱数同然の重み、val≒3.5) が 3.5 < inf で「改善」と判定され、
            # smart_mahjong_base_policy_v3.pth と sl_baseline_frozen.pth を
            # 乱数で上書きしてしまう。しかも見張り番からは正常に見える
            # (プロセスは生きていて、チェックポイントも更新され続ける)。
            # 数十時間の学習が音も無く消えるので、ここは必ず止める。
            print(f" -> [Fatal] 再開に失敗しました ({type(exc).__name__}: {exc})")
            print("    読めないまま最初から走ると最良重みを乱数で上書きします。")
            print("    チェックポイントを調べるか、バックアップから戻してください。")
            raise

    def validate() -> tuple[float, float, dict]:
        model.eval()
        metrics = MetricAccumulator()
        running, running_pol, batches = 0.0, 0.0, 0
        seen = 0
        with torch.no_grad():
            for batch in val_loader:
                total, parts_t, out, _ = compute_losses(batch, need_outputs=True)
                running += float(total)
                running_pol += float(parts_t["policy"])
                batches += 1
                logits_m, target_v, value_v, value_t, tenpai_v, tenpai_t, waits_v, waits_t = out
                metrics.update(
                    logits_m.float().cpu(), target_v.cpu(), batch["decision_type"],
                    value_v.float().cpu(), value_t.float().cpu(),
                    tenpai_v.float().cpu(), tenpai_t.float().cpu(),
                    waits_v.float().cpu(), waits_t.float().cpu(),
                )
                seen += len(batch["target_action"])
                if seen >= val_samples:
                    break
        model.train()
        return running / max(1, batches), running_pol / max(1, batches), metrics.summary()

    def record_validation(epoch_idx: int, train_loss: float, val_loss: float,
                          val_policy_loss: float, summary: dict) -> bool:
        nonlocal best_val, stall, last_ckpt_at
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_metrics"].append(summary)

        header = HISTORY_COLUMNS
        new_file = not os.path.exists(path_history)
        if not new_file:
            with open(path_history, newline="", encoding="utf-8") as fh:
                existing = next(csv.reader(fh), [])
            if existing != list(header):
                backup = f"{os.path.splitext(path_history)[0]}.old.csv"
                safe_replace(path_history, backup)
                print(f"   -> [Info] 履歴の列が変わったので {backup} に退避しました")
                new_file = True
        with open(path_history, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(header)
            writer.writerow([
                step, epoch_idx + 1, f"{scheduler.get_last_lr()[0]:.3e}",
                f"{train_loss:.4f}", f"{val_loss:.4f}",
                f"{summary['acc_discard']:.4f}", f"{summary['acc_response']:.4f}",
                f"{summary['acc_riichi']:.4f}", f"{summary['top3']:.4f}",
                f"{summary['value_mae']:.4f}", f"{summary['tenpai_acc']:.4f}",
                f"{summary['waits_f1']:.4f}", f"{samples_per_sec:.0f}",
                f"{grad_norm:.4f}", f"{val_policy_loss:.4f}",
            ])

        progress = step / max(1, total_steps)
        print(
            f"[{step:>8,}/{total_steps:,} {progress:5.1%} "
            f"{samples_per_sec:.0f} samples/s] "
            f"train={train_loss:.4f} val={val_loss:.4f} pol={val_policy_loss:.4f} | "
            f"打牌={summary['acc_discard']:.3f} 応答={summary['acc_response']:.3f} "
            f"立直={summary['acc_riichi']:.3f} | top3={summary['top3']:.3f} | "
            f"value MAE={summary['value_mae']:.3f} waits F1={summary['waits_f1']:.3f} | "
            f"LR={scheduler.get_last_lr()[0]:.2e}"
        )

        score_metric = val_policy_loss if ckpt_metric == "policy" else val_loss
        if score_metric < best_val:
            best_val = score_metric
            stall = 0
            weights = model.state_dict()
            atomic_save(weights, path_base)
            atomic_save(weights, path_frozen)
            atomic_write_json(
                {"step": step, "epoch": epoch_idx + 1, "val_loss": val_loss,
                 "val_policy_loss": val_policy_loss, **summary},
                path_metrics,
            )
            print(f"   -> [Update] ベースポリシー + 凍結ベースラインを保存しました ({ckpt_metric}={score_metric:.4f})")
        else:
            stall += 1
            print(f"   -> 改善なし ({stall}/{patience})")

        save_resume_state(step, epoch_idx, best_val, stall)
        last_ckpt_at = time.time()
        return stall >= patience

    model.train()
    # スループットは it/s ではなく **サンプル/秒** で見ること。
    throughput_start = time.time()
    last_ckpt_at = time.time()
    pause_check_every = max(accumulation_steps, (50 // max(1, accumulation_steps)) * max(1, accumulation_steps))
    print(f" -> [Pause] いつでも止められます: `touch {stop_file}` か Ctrl+C。"
          f"次の確認点 ({pause_check_every} ステップごと) で保存して終了します。"
          f"\n    定期保存は {ckpt_minutes:g} 分ごと。再開は同じコマンドをもう一度。")
    throughput_samples = 0
    samples_per_sec = 0.0
    grad_norm = 0.0
    tiny_grad_streak = 0
    _last_logits = None
    last_val_step = step
    last_epoch = start_epoch
    running_t = torch.zeros((), device=device)
    running_n = 0

    for epoch in range(start_epoch, epochs):
        if stop:
            break
        last_epoch = epoch
        train_ds.set_epoch(epoch)
        skip_batches = max(0, step - epoch * steps_per_epoch)
        train_sampler.set_position(epoch, skip_batches * batch_size)
        if skip_batches:
            print(f" -> [Resume] epoch {epoch + 1} の先頭 {skip_batches:,} バッチ "
                  f"({skip_batches * batch_size:,} サンプル) を飛ばします")
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{epochs}]", leave=False)
        running_t = torch.zeros((), device=device)
        running_n = 0

        for batch in pbar:
            total, parts_t, _, _last_logits = compute_losses(batch, need_outputs=False)
            (total / accumulation_steps).backward()
            running_t = running_t + total.detach()
            running_n += 1
            step += 1
            if step % accumulation_steps == 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                )
                if grad_norm < 1e-2:
                    tiny_grad_streak += 1
                    if tiny_grad_streak == 10:
                        print(
                            f"\n[Broken Backward] |grad| が {grad_norm:.2e} まで潰れています "
                            "(健全なら 1〜10)。損失値は正しく見えても学習は無意味です。"
                            " DirectML で使ってはいけない API を踏んでいないか "
                            "README_REBUILD.md の一覧を確認してください。"
                        )
                else:
                    tiny_grad_streak = 0
                optimizer.step()
                optimizer.zero_grad()
                if (step // accumulation_steps) <= opt_steps_total:
                    scheduler.step()
            throughput_samples += len(batch["target_action"])

            if max_steps and step >= int(max_steps):
                print(f"\n*** 打ち切り: max-steps {int(max_steps):,} に到達しました ***")
                stop = True
                break

            # --- 一時停止と定期保存 (gradient accumulation の境界に揃える) ------
            if step % pause_check_every == 0:
                why = should_stop()
                if why:
                    save_resume_state(step, epoch, best_val, stall)
                    print(f"\n*** [Pause] {why} により {step:,} ステップで保存して停止します ***")
                    print("    続きから再開するには、同じコマンドをもう一度実行してください。")
                    if stop_file and os.path.exists(stop_file):
                        try:
                            os.remove(stop_file)
                            print(f"    ({stop_file} は消しました)")
                        except OSError:
                            print(f"    ★ {stop_file} を消せませんでした。手で消してください。")
                    pbar.close()
                    sys.exit(3)
                if ckpt_minutes and time.time() - last_ckpt_at > ckpt_minutes * 60:
                    save_resume_state(step, epoch, best_val, stall)
                    last_ckpt_at = time.time()

            if step % 50 == 0:
                elapsed = time.time() - throughput_start
                if elapsed > 0:
                    samples_per_sec = throughput_samples / elapsed
                remaining = (total_steps - step) * batch_size / max(samples_per_sec, 1e-6)
                parts_f = {k: float(v) for k, v in parts_t.items()}
                pbar.set_postfix({
                    "samples/s": f"{samples_per_sec:.0f}",
                    "残り": f"{remaining / 3600:.1f}h",
                    **{k: f"{v:.3f}" for k, v in parts_f.items()},
                })
                if elapsed > 120:
                    throughput_start, throughput_samples = time.time(), 0

            if step % max(1, val_interval // 4) == 0:
                with torch.no_grad():
                    logit_scale = float(_last_logits.abs().max()) if _last_logits is not None else 0.0
                if logit_scale > 100.0:
                    print(f"⚠️ [Diverging] step {step:,}: |logits|max={logit_scale:.0f} "
                          "(健全なら 20 以下)。方策ヘッドが発散しています。")

            if step % val_interval == 0:
                elapsed = time.time() - throughput_start
                if elapsed > 0 and throughput_samples > 0:
                    samples_per_sec = throughput_samples / elapsed
                train_loss = float(running_t) / max(1, running_n)
                running_t = torch.zeros((), device=device)
                running_n = 0
                val_loss, val_policy_loss, summary = validate()
                last_val_step = step
                throughput_start, throughput_samples = time.time(), 0

                if record_validation(epoch, train_loss, val_loss, val_policy_loss, summary):
                    print(f"*** 早期終了: {step:,} ステップで打ち切り ***")
                    stop = True
                    break
        pbar.close()

    if step > 0 and last_val_step != step and stall < patience:
        elapsed = time.time() - throughput_start
        if elapsed > 0 and throughput_samples > 0:
            samples_per_sec = throughput_samples / elapsed
        train_loss = float(running_t) / max(1, running_n) if running_n > 0 else 0.0
        val_loss, val_policy_loss, summary = validate()
        record_validation(last_epoch, train_loss, val_loss, val_policy_loss, summary)

    plot_training_history(history, out_path=path_curve)

    # 凍結ベースラインは検証のたびに書いているが、最後にもう一度そろえておく。
    # (以後の全実験の恒久的な比較基準。RL の rolling baseline とは別物)
    if os.path.exists(path_base):
        frozen = torch.load(path_base, map_location="cpu", weights_only=False)
        atomic_save(frozen, path_frozen)
        print(f" -> [Info] 凍結ベースラインを保存しました: {path_frozen}")

        sd = torch.load(path_base, map_location="cpu", weights_only=False)
        if "policy_out.weight" in sd:
            norms = sd["policy_out.weight"].float().norm(dim=1)
            reference = float(norms[:34].median())
            print(f" -> [Head Check] 打牌行ノルム中央値 = {reference:.3f}")
            targets = (A.RIICHI, A.RON, A.TSUMO, A.PASS_RESPONSE, A.PON, A.CHI_LEFT)
            idx = {a: a for a in targets}
        else:
            norms = sd["policy_other.weight"].float().norm(dim=1)   # 37..53 の 17 手
            reference = float(norms.median())
            print(f" -> [Head Check] 空間ヘッド。非打牌 17 手のノルム中央値 = {reference:.3f}"
                  f" (打牌は conv なので次元が違い、直接は比べられない)")
            targets = (A.RIICHI, A.RON, A.TSUMO, A.PASS_RESPONSE, A.PON, A.CHI_LEFT)
            idx = {a: a - 37 for a in targets}
        for action in targets:
            v = float(norms[idx[action]])
            ratio = v / max(reference, 1e-8)
            flag = "OK" if ratio > 0.5 else "**DEAD**"
            print(f"      {A.ACTION_NAMES[action]:<16} |w|={v:.3f} ({ratio:.2f}x) {flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v4")
    ap.add_argument("--epochs", type=int, default=None,
                    help="エポック数。未指定なら --max-samples から自動計算する")
    ap.add_argument("--max-samples", type=int, default=250_000_000,
                    help="学習で見る総サンプル数の予算 (既定 2.5 億)")
    ap.add_argument("--val-interval", type=int, default=4000, help="検証を行うステップ間隔")
    ap.add_argument("--val-samples", type=int, default=60000, help="1 回の検証で使うサンプル数")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--accumulation-steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=20,
                    help="この回数だけ検証で改善しなければ打ち切る (検証は --val-interval 毎)")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--lambda-value", type=float, default=0.5)
    ap.add_argument("--lambda-tenpai", type=float, default=0.3)
    ap.add_argument("--lambda-danger", type=float, default=0.3)
    ap.add_argument("--lambda-dealin", type=float, default=0.0,
                    help="第二十九章 第 3 項。放銃点数 log1p(点/1000) の回帰頭の重み。0 で無効 (既定)。schema 5 の h5 が要る")
    ap.add_argument("--lambda-outcome", type=float, default=0.0,
                    help="第二十九章 第 5 項。局の結末 4 分類 (自摸/放銃/他家和了/流局) の重み")
    ap.add_argument("--lambda-waits", type=float, default=1.0,
                    help="補助頭の重み。0 にすると方策のみで学習する (切り分け用)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="学習率を --lr のまま固定する (warmup / cosine を無効化。切り分け用)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="この step 数で打ち切る。短い切り分け実験用 "
                         "(--max-samples はエポック数の逆算にしか使われない点に注意)")
    ap.add_argument("--dropout", type=float, default=0.30,
                    help="第二十九章 第 5 項。105.7M サンプルに 39M パラメータは欠適合の側で、"
                         "0.30 は RL の KL 基準値を 0 でなくして診断を汚す。再学習では 0.05")
    ap.add_argument("--spatial-heads", action="store_true",
                    help="第二十九章 第 2 項。打牌/danger/waits を trunk の (4,9) 格子に"
                         "1x1 conv で載せる。34 マスがそのまま 34 種の牌なので、"
                         "位置を潰してから線形層で作り直す必要が無い。FLOPs はむしろ減る")
    ap.add_argument("--train-limit", type=int, default=None,
                    help="train の先頭 N 行だけを使う。第十七段 (同じサンプル予算で "
                         "反復回数だけを変える実験) 用。対局は既にシャッフル済みなので "
                         "先頭 N 行は対局の無作為抽出になる")
    ap.add_argument("--value-classes", type=int, default=1,
                    help="1 = 従来のスカラー回帰 (既存チェックポイントと互換)。"
                         "4 = 順位分布 (第二十九章 第 5 項)。局収支は予測不能なので目標を移す")
    ap.add_argument("--decision-weights", default=None,
                    help="打牌,応答,立直 の損失重み (例 1,1,3)。既定は等重み=従来どおり。"
                         "均等化 (1,3.6,24.7) は行き過ぎ — 第六段で立直軸は既にほぼ最適と出ている")
    ap.add_argument("--ckpt-minutes", type=float, default=10.0,
                    help="再開用の状態を保存する間隔 (分)。0 で無効。"
                         "検証のたびの保存とは別に、時間で刻む。異常終了で失うのはこの時間まで")
    ap.add_argument("--stop-file", default="sl_stop.flag",
                    help="このファイルを作ると、次の確認点で保存して綺麗に終了する。"
                         "同じコマンドを再実行すれば続きから走る。終了時に自動で消す")
    ap.add_argument(
        "--tag", default="",
        help="成果物のファイル名に付ける接尾辞。切り分け実験用 "
             "(例 --tag probe -> sl_history_probe.csv)。本番の再開状態には触れない",
    )
    ap.add_argument(
        "--final-value-weight", type=float, default=0.5,
        help="価値目標に占める終局順位点の重み (0=局収支のみ, 1=順位点のみ)",
    )
    ap.add_argument("--init-seed", type=int, default=None,
                    help="重みの初期値だけを変える種 (取り出す順は変えない)。既定は従来どおり")
    ap.add_argument("--arch", choices=("legacy", "v2_fast", "v2_modern"), default="legacy",
                    help="ネットワーク構造: legacy / v2_fast (無ドロップアウト+系列マスク+空間頭) / v2_modern (1D花色対称)")
    ap.add_argument("--sampler", choices=("chunk", "random"), default="chunk",
                    help="サンプラ: chunk (256行チャンク塊シャッフル) / random (全体順列)")
    ap.add_argument("--ckpt-metric", choices=("policy", "total"), default="policy",
                    help="最良重みの更新判定に使う検証指標: policy / total")
    ap.add_argument("--clean-aux-loss", action="store_true",
                    help="安定 BCE + 聴牌/非S条件付き danger/waits + 放銃重み付き Huber + 和了時の smoothing 無効化を使う")
    args = ap.parse_args()

    if not os.path.exists(os.path.join(args.data, "train_dataset.h5")):
        raise SystemExit(
            f"データセットが見つかりません: {args.data}\n"
            "先に `python data_builder.py --out data_v4` を実行してください。"
        )
    if args.epochs is None:
        with h5py.File(os.path.join(args.data, "train_dataset.h5"), "r") as _f:
            n_train = _f["target_action"].shape[0]
        if args.train_limit:
            n_train = min(n_train, int(args.train_limit))
        args.epochs = max(1, math.ceil(args.max_samples / max(1, n_train)))
        if args.max_steps is None and args.max_samples < args.epochs * n_train:
            args.max_steps = max(1, args.max_samples // args.batch_size)
        print(
            f"train {n_train:,} サンプル / 予算 {args.max_samples:,} "
            f"-> エポック数={args.epochs}, max_steps={args.max_steps}"
        )

    train_supervised_multitask(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        lr=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        final_value_weight=args.final_value_weight,
        val_interval=args.val_interval,
        val_samples=args.val_samples,
        tag=args.tag,
        max_steps=args.max_steps,
        no_warmup=args.no_warmup,
        ckpt_minutes=args.ckpt_minutes,
        stop_file=args.stop_file,
        dropout=args.dropout,
        value_classes=args.value_classes,
        spatial_heads=args.spatial_heads,
        train_limit=args.train_limit,
        decision_weights=([float(x) for x in args.decision_weights.split(",")]
                          if args.decision_weights else None),
        lambda_value=args.lambda_value,
        lambda_tenpai=args.lambda_tenpai,
        lambda_danger=args.lambda_danger,
        lambda_waits=args.lambda_waits,
        lambda_dealin=args.lambda_dealin,
        lambda_outcome=args.lambda_outcome,
        init_seed=args.init_seed,
        arch=args.arch,
        sampler=args.sampler,
        ckpt_metric=args.ckpt_metric,
        clean_aux_loss=args.clean_aux_loss,
    )
