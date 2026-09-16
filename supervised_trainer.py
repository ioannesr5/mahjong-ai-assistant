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
import os
import signal
import sys
import time

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

import actions as A
from feature_extractor import SEQ_PAD_TOKEN
from models import (
    PLACEMENT_POINTS,
    DirectMLSafeAdamW,
    SmartMahjongMultiTaskNet,
    directml_safe_bce_with_logits,
    directml_safe_huber,
    directml_safe_weighted_bce,
)
from state_codec import unpack_state
from feature_extractor_v2 import to_model_input

# 成果物のパスは train_supervised_multitask(tag=...) の中で組み立てる。
# 既定 (tag="") のときは従来どおり sl_train_state.pth / sl_history.csv になる。

# 学習履歴 CSV の列。ここを変えたら既存ファイルは自動で退避される。
HISTORY_COLUMNS = (
    "step", "epoch", "lr", "train_loss", "val_loss",
    "acc_discard", "acc_response", "acc_riichi", "top3",
    "value_mae", "tenpai_acc", "waits_f1", "samples_per_sec", "grad_norm",
)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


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
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            if attempt == 4:
                print(f" -> [Warn] {path} の置換に 5 回失敗しました ({exc})。"
                      f"{tmp} を残して続行します")
                return
            time.sleep(2.0)


def atomic_write_json(obj, path: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)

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

    def __call__(self, state_2d, action, legal_mask, waits, danger, seq_hist, dealin=None):
        """dealin (放銃点数 102) も牌ごとの量なので、同じ置換を掛ける。

        【2026-08-31 に足した】ここを忘れると
        「状態と点数ラベルが食い違うサンプル」を量産する。
        旧コードが target_discard しか置換していなかったのと同じ事故になる。
        None のときは何もしない (schema 4 の h5 との互換)。
        """
        perm = self.rng.permutation(3)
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
    ds = f["target_action"]
    if not ds.is_virtual:
        return
    base = os.path.dirname(os.path.abspath(h5_path))
    for vs in ds.virtual_sources():
        name = vs.file_name
        path = name if os.path.isabs(name) else os.path.join(base, name)
        if not os.path.exists(path):
            raise SystemExit(f"★ {h5_path} の分片 {name} が無い。"
                             "VDS はその範囲を黙って 0 で返すので読み込みを拒む")
        need = vs.vspace.get_select_npoints()
        with h5py.File(path, "r") as g:
            have = g[vs.dset_name].shape[0]
        if have < need:
            raise SystemExit(f"★ {h5_path} の分片 {name} は {have} 行しか無い (必要 {need})。"
                             "読み込みを拒む")


class MahjongSupervisedDataset(Dataset):
    """data_builder v3 形式 (state_bin / state_ctx / state_dec) を読む"""

    def __init__(self, h5_path: str, is_train: bool = False, seed: int = 0,
                 chunk_cache_bytes: int = 256 * 1024 * 1024,
                 limit: int | None = None):
        self.h5_path = h5_path
        self.is_train = is_train
        self.seed = seed
        self.chunk_cache_bytes = chunk_cache_bytes
        self.file = None
        self.augmenter = None
        with h5py.File(h5_path, "r") as f:
            _assert_virtual_sources_present(f, h5_path)
            self.length = f["target_action"].shape[0]
            # 【limit の意味 2026-08-31】先頭 limit 行だけを使う。第十七段
            # (同じサンプル予算で「反復回数」だけを変える実験) のために足した。
            #
            # **先頭を切って良い理由**: data_builder は対局リストを
            # rng.permutation(seed=20260818) でシャッフルしてから train/val/test に
            # 切っている (data_builder.py の 314-325 行)。つまり train の行は
            # 既に対局単位でランダム順に並んでおり、先頭 N 行は対局の無作為抽出になる。
            # ファイル名順のまま切っていたら「2024 年前半だけ」になって、
            # 池の大きさと時期がまざってしまうところだった。
            if limit is not None:
                if limit <= 0 or limit > self.length:
                    raise ValueError(
                        f"limit={limit} は 1〜{self.length} の範囲外です ({h5_path})")
                self.length = int(limit)
            self.attrs = dict(f.attrs)
            # 【schema 5 で追加 2026-08-31】放銃点数 (第二十九章 第 3 項)。
            # 4 の h5 にはこの列が無いので、有無を見て分岐する。
            # **無いときはゼロを返す**のではなく、持っていないことを明示して
            # 学習側が重みを 0 にできるようにする (ゼロを目標に学習させない)。
            self.has_dealin = "target_dealin_pt" in f
            self.has_outcome = "target_kyoku_outcome" in f
        supported = (4, 5, 6)
        got = int(self.attrs.get("schema_version", -1))
        if got not in supported:
            raise ValueError(
                f"{h5_path} の schema_version={got} は "
                f"想定 {supported} のいずれでもありません。data_builder.py で作り直してください。"
            )
        # 【schema 6 = 特徴量 v2 2026-09-16】状態は state_u8 (130, 34)、条件 66、系列 128
        self.v2 = got == 6
        if self.v2:
            import feature_extractor_v2 as FV2
            scale = np.asarray(self.attrs.get("channel_scale"), dtype=np.float32)
            if scale.shape != FV2.CHANNEL_SCALE.shape or not np.array_equal(scale, FV2.CHANNEL_SCALE):
                raise ValueError(f"{h5_path} の channel_scale が現行の feature_extractor_v2 と違う。作り直すこと")
        from models import FEATURE_ARCH
        self.arch = dict(FEATURE_ARCH["v2" if self.v2 else "v1"])

    def __len__(self):
        return self.length

    def _ensure_open(self):
        if self.file is None:
            # 【重要】チャンクキャッシュの既定は 1 MB だが、このデータセットの
            # 1 チャンクは約 1.8 MB あるため、既定のままだとサンプルを 1 つ読むたびに
            # チャンク全体を読み直して展開することになる (読み出し増幅)。
            self.file = h5py.File(
                self.h5_path, "r", rdcc_nbytes=self.chunk_cache_bytes, rdcc_nslots=100003
            )
            worker = torch.utils.data.get_worker_info()
            wid = worker.id if worker else 0
            aug_cls = SuitPermutationAugmenterV2 if self.v2 else SuitPermutationAugmenter
            self.augmenter = aug_cls(np.random.default_rng(self.seed + wid))

    def __getitem__(self, idx):
        self._ensure_open()
        f = self.file
        if self.v2:
            state_2d = torch.from_numpy(to_model_input(f["state_u8"][idx]))
        else:
            state_2d = torch.from_numpy(
                unpack_state(f["state_bin"][idx], f["state_ctx"][idx], f["state_dec"][idx])
            )
        cond_vec = torch.from_numpy(f["cond_vec"][idx].astype(np.float32))
        seq_hist = torch.from_numpy(f["seq_hist"][idx].astype(np.int64))
        action = int(f["target_action"][idx])
        legal_mask = torch.from_numpy(f["legal_mask"][idx].astype(np.float32))
        decision_type = int(f["decision_type"][idx])
        score = torch.tensor(float(f["target_score"][idx]), dtype=torch.float32)
        score_final = torch.tensor(float(f["target_score_final"][idx]), dtype=torch.float32)
        tenpai = torch.from_numpy(f["target_tenpai"][idx].astype(np.float32))
        danger = torch.from_numpy(f["target_danger"][idx].astype(np.float32))
        waits = torch.from_numpy(f["target_waits"][idx].astype(np.float32))
        # h5 には 100 点単位の int16 で入っている。ここで点に戻す。
        dealin = (torch.from_numpy(
                      f["target_dealin_pt"][idx].astype(np.float32) * 100.0)
                  if self.has_dealin else torch.zeros(102))
        outcome = int(f["target_kyoku_outcome"][idx]) if self.has_outcome else 3

        if self.is_train and self.v2:
            state_2d, cond_vec, action, legal_mask, waits, danger, seq_hist, dealin = self.augmenter(
                state_2d, cond_vec, action, legal_mask, waits, danger, seq_hist, dealin
            )
        elif self.is_train:
            state_2d, action, legal_mask, waits, danger, seq_hist, dealin = self.augmenter(
                state_2d, action, legal_mask, waits, danger, seq_hist, dealin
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
    if label_smoothing > 0.0:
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
        limit=train_limit,
    )
    val_ds = MahjongSupervisedDataset(os.path.join(data_dir, "val_dataset.h5"), is_train=False)
    if train_limit:
        with h5py.File(os.path.join(data_dir, "train_dataset.h5"), "r") as _f:
            _full = _f["target_action"].shape[0]
        print(f"★ train を先頭 {len(train_ds):,} 行に制限 (全体 {_full:,} の "
              f"{len(train_ds)/_full:.1%})")
    print(f"データセット: train={len(train_ds):,} / val={len(val_ds):,}")
    print(f"  feature_version={train_ds.attrs.get('feature_version')} "
          f"builder={str(train_ds.attrs.get('builder_git_hash'))[:8]}")

    # shuffle=True ではなく ResumableRandomSampler を使う。理由はその docstring。
    # (要約: 固定シード + 再開のたびに順列の先頭から、で同じデータを繰り返していた)
    train_sampler = ResumableRandomSampler(len(train_ds), seed=seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0, drop_last=True,
    )
    # 【修正】検証は num_workers=0 (メインプロセスで読む) にする。
    #
    # 2026-08-23、step 100,000 からの再開で 7 回クラッシュした。真因は
    #   RuntimeError: Couldn't open shared event: <torch_..._event>, error code: <2>
    #   (= ERROR_FILE_NOT_FOUND。worker の名前付き共有オブジェクトを親が開けない)
    # メモリでもディスクでもない (空き 9GB / ページファイル 36GB 中 147MB /
    # ディスク 716GB 空き)。Windows の名前付きオブジェクト周りの問題。
    #
    # ここが効く理由: 両方の loader が persistent_workers=True なので
    # worker は合計 8 個常駐し、しかも **検証用の 4 個は 2,000 ステップのあいだ
    # 遊んでから叩き起こされる**。長時間アイドルした名前付きイベントを
    # 再取得する場面がまさにこのエラーの典型で、実際クラッシュは検証直後に起きた。
    #
    # 代償は小さい: 検証は 40,000 サンプルを 2,000 ステップに 1 回だけ。
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=True,
    )

    # 入力の形 (通道・条件次元・系列の語彙と長さ) はデータセットの版から決める。v1 なら従来と同じ値
    print(f"  入力の構成: {train_ds.arch}")
    if init_seed is not None:
        # 【--init-seed 2026-09-17】重みの初期値だけを変える (取り出す順・増広の置換は seed のまま)。
        # 第二十九段で「同じ局面列・違う初期値」の腕を作り、初期値の揺れの物差しにする。
        # 既定の None では何もしない (従来と 1 ビットも変わらない)
        print(f"  重みの初期値の種: {init_seed}")
        torch.manual_seed(int(init_seed))
    model = SmartMahjongMultiTaskNet(**train_ds.arch, num_blocks=18,
                                     dropout_p=dropout, value_classes=value_classes,
                                     spatial_heads=spatial_heads,
                                     dealin_head=bool(lambda_dealin),
                                     outcome_head=bool(lambda_outcome)).to(device)
    print(f"モデル: dropout={dropout} / 価値ヘッド={value_classes} way"
          + (" (順位分布)" if value_classes > 1 else " (スカラー回帰)"))
    if value_classes > 1:
        print("  ★ value_mae の基準が変わります: 混合 (0.5*局収支 + 0.5*ウマ) -> ウマのみ。"
              "\n    過去の実行の value_mae とは直接比べられません。")
    if decision_weights is not None:
        print(f"決定種別の損失重み: 打牌 {decision_weights[0]:.2f} / "
              f"応答 {decision_weights[1]:.2f} / 立直 {decision_weights[2]:.2f}")
    optimizer = DirectMLSafeAdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    # スケジューラは「検証サイクル」ごとに進める (エポックではなく)
    #
    # 【なぜ max_steps を見るのか】ここを len(train_loader) * epochs だけで決めていると、
    # --max-steps で短く打ち切る切り分け実験のとき **warmup が終わる前に走行が終わる**。
    # 2026-08-31 の第十六段が実際にそうなった: 1 エポック 413,055 ステップ /
    # val_interval 3,000 -> cycles 137 -> warmup 6 サイクル = 18,000 ステップ。
    # 予定していた 15,625 ステップの試走は **全区間が warmup 内** で、
    # 学習率は --lr 1e-4 に一度も到達せず (実測 step 9,000 で 5.05e-05)、
    # cosine 減衰も一切かからない。構成を比べるどころではない。
    sched_steps = len(train_loader) * epochs
    if max_steps:
        sched_steps = min(sched_steps, int(max_steps))
    cycles = max(2, sched_steps // max(1, val_interval))
    warmup_cycles = max(1, cycles // 20)
    if no_warmup:
        # 切り分け用: 学習率を lr のまま固定する (warmup も cosine もかけない)
        scheduler = LambdaLR(optimizer, lr_lambda=lambda _cycle: 1.0)
    else:
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(optimizer, start_factor=0.01, total_iters=warmup_cycles),
                CosineAnnealingLR(optimizer, T_max=max(1, cycles - warmup_cycles), eta_min=1e-6),
            ],
            milestones=[warmup_cycles],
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

    def compute_losses(batch):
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
        loss_policy, masked_logits = masked_cross_entropy(
            logits, legal, target, label_smoothing=label_smoothing, sample_weight=sw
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
        loss_tenpai = (directml_safe_bce_with_logits(tenpai, tenpai_true)
                       if lambda_tenpai else zero)
        loss_danger = (directml_safe_bce_with_logits(danger, danger_true)
                       if lambda_danger else zero)
        loss_waits = (directml_safe_weighted_bce(waits, waits_true, waits_pos_weight)
                      if lambda_waits else zero)
        # 【第二十九章 第 3 項】放銃点数の回帰。目標は log1p(点数/1000)。
        # 素の点数で回帰すると裾 (最大 18,000、中央 3,900) が損失を支配し、
        # 頻度の高い 1,000〜3,900 の刻みが潰れる。対数なら「倍率の誤差」を
        # 等しく罰することになり、押し引きで意味を持つのもそちらの尺度。
        # 待ちでないマスの目標は 0 (= log1p(0)) なので、
        # 「危険な牌がどれか」と「それがいくらか」を 1 つの頭が同時に学ぶ。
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
        parts = {
            "policy": float(loss_policy),
            "value": float(loss_value),
            "tenpai": float(loss_tenpai),
            "danger": float(loss_danger),
            "waits": float(loss_waits),
            "dealin": float(loss_dealin),
            "outcome": float(loss_outcome),
        }
        # 【value_mae の基準について】4 way のときは期待順位点に戻して測るが、
        # 比べる相手も target_value_final (ウマ) に変える。
        # 既定の混合 (0.5*局収支 + 0.5*ウマ) と比べたら別物の比較になる。
        # **指標の意味が黙って変わるのが一番たちが悪い** ので、
        # 起動時に一度はっきり印字する (下の「モデル:」の行の直後)。
        value_scalar = model.expected_placement(value).squeeze(-1)
        value_ref = (batch["target_value_final"].to(device) if model.value_classes > 1
                     else value_true)
        outputs = (masked_logits, target, value_scalar, value_ref, tenpai, tenpai_true, waits, waits_true)
        return total, parts, outputs, logits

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
                        disk_best = float(json.load(fh)["val_loss"])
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

    def validate() -> tuple[float, dict]:
        model.eval()
        metrics = MetricAccumulator()
        running, batches = 0.0, 0
        seen = 0
        with torch.no_grad():
            for batch in val_loader:
                total, _, out, _ = compute_losses(batch)
                running += float(total)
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
        return running / max(1, batches), metrics.summary()

    model.train()
    # スループットは it/s ではなく **サンプル/秒** で見ること。
    # it/s はバッチサイズが変わると比較できない
    # (batch 256 で 3.23 it/s = 827 サンプル/秒 < batch 512 で 1.81 it/s = 927 サンプル/秒)。
    throughput_start = time.time()
    last_ckpt_at = time.time()
    print(f" -> [Pause] いつでも止められます: `touch {stop_file}` か Ctrl+C。"
          f"次の確認点 (50 バッチごと) で保存して終了します。"
          f"\n    定期保存は {ckpt_minutes:g} 分ごと。再開は同じコマンドをもう一度。")
    throughput_samples = 0
    samples_per_sec = 0.0
    # 【必須の計器】勾配ノルム。健全な値は 1〜10。
    # nn.SmoothL1Loss の不具合ではこれが 1e-4 まで潰れたが、Adam は勾配の大きさに
    # 不変なので損失も進捗も「動いているように」見え続けた。
    # この 1 列が無かったせいで発見が数日遅れている。絶対に消さないこと。
    grad_norm = 0.0
    tiny_grad_streak = 0
    _last_logits = None

    for epoch in range(start_epoch, epochs):
        if stop:
            break
        # この epoch で既に消費したバッチ数だけ順列の先頭を飛ばす。
        # step はバッチ数の通し番号なので、epoch 内の位置は引き算で出る。
        # (チェックポイントの形式を変えずに済むので、既存の
        #  sl_train_state.pth からそのまま再開できる)
        # 正常に epoch を走り切った場合は step == epoch * steps_per_epoch
        # なので、2 周目以降は skip=0 になる。
        skip_batches = max(0, step - epoch * steps_per_epoch)
        train_sampler.set_position(epoch, skip_batches * batch_size)
        if skip_batches:
            print(f" -> [Resume] epoch {epoch + 1} の先頭 {skip_batches:,} バッチ "
                  f"({skip_batches * batch_size:,} サンプル) を飛ばします")
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{epochs}]", leave=False)
        running, running_n = 0.0, 0

        for batch in pbar:
            total, parts, _, _last_logits = compute_losses(batch)
            (total / accumulation_steps).backward()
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
            running += float(total)
            running_n += 1
            throughput_samples += len(batch["target_action"])
            if max_steps and step >= int(max_steps):
                print(f"\n*** 打ち切り: max-steps {int(max_steps):,} に到達しました ***")
                stop = True
                # 【必須】stop はエポックループの先頭でしか見ていないので、
                # ここで break しないと現在のエポック (41 万ステップ) を走り切ってしまう。
                break
            # --- 一時停止と定期保存 (2026-08-31) -----------------------------
            # 50 バッチに 1 回だけ確認する。os.path.exists は安いが、
            # 1 バッチごとに叩くと 41 万回 x エポック数ぶん無駄になる。
            # 50 バッチは実測で約 1 分なので、止めたいときの待ちとしては十分短い。
            if step % 50 == 0:
                why = should_stop()
                if why:
                    save_resume_state(step, epoch, best_val, stall)
                    print(f"\n*** [Pause] {why} により {step:,} ステップで保存して停止します ***")
                    print("    続きから再開するには、同じコマンドをもう一度実行してください。")
                    if stop_file and os.path.exists(stop_file):
                        # 消しておかないと、次の起動が即座にまた止まる
                        try:
                            os.remove(stop_file)
                            print(f"    ({stop_file} は消しました)")
                        except OSError:
                            print(f"    ★ {stop_file} を消せませんでした。手で消してください。")
                    pbar.close()
                    return
                if ckpt_minutes and time.time() - last_ckpt_at > ckpt_minutes * 60:
                    save_resume_state(step, epoch, best_val, stall)
                    last_ckpt_at = time.time()

            if step % 50 == 0:
                elapsed = time.time() - throughput_start
                if elapsed > 0:
                    samples_per_sec = throughput_samples / elapsed
                remaining = (total_steps - step) * batch_size / max(samples_per_sec, 1e-6)
                pbar.set_postfix({
                    "samples/s": f"{samples_per_sec:.0f}",
                    "残り": f"{remaining / 3600:.1f}h",
                    **{k: f"{v:.3f}" for k, v in parts.items()},
                })
                # 計測は直近の区間だけを見るため定期的にリセットする
                if elapsed > 120:
                    throughput_start, throughput_samples = time.time(), 0

            if step % (val_interval // 4) == 0:
                # 【監視】policy_out には正規化層が無いので、ここだけが暴走しうる。
                # 実際に step 68,000 で |logits| が 555 に達し、
                # モデルが「自信を持って間違える」状態になっていた。
                with torch.no_grad():
                    logit_scale = float(_last_logits.abs().max()) if _last_logits is not None else 0.0
                if logit_scale > 100.0:
                    print(f"⚠️ [Diverging] step {step:,}: |logits|max={logit_scale:.0f} "
                          "(健全なら 20 以下)。方策ヘッドが発散しています。")

            if step % val_interval == 0:
                train_loss = running / max(1, running_n)
                running, running_n = 0.0, 0
                val_loss, summary = validate()
                scheduler.step()

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                history["val_metrics"].append(summary)

                # 【追加】改善したときだけ指標を保存していると、
                # 「最良が最初の検証のまま止まっている」ときに途中経過が一切残らず、
                # 何が起きているのか後から追えない。毎回 CSV に落とす。
                # 【注意】列を追加したあと既存ファイルに追記すると、
                # 「ヘッダは 13 列なのに以降の行は 14 列」というズレたファイルになる
                # (実際に grad_norm を足したときにこれが起きた)。
                # ヘッダが想定と違うときは古いファイルを退避して書き直す。
                header = HISTORY_COLUMNS
                new_file = not os.path.exists(path_history)
                if not new_file:
                    with open(path_history, newline="", encoding="utf-8") as fh:
                        existing = next(csv.reader(fh), [])
                    if existing != list(header):
                        backup = f"{os.path.splitext(path_history)[0]}.old.csv"
                        os.replace(path_history, backup)
                        print(f"   -> [Info] 履歴の列が変わったので {backup} に退避しました")
                        new_file = True
                with open(path_history, "a", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    if new_file:
                        writer.writerow(header)
                    writer.writerow([
                        step, epoch + 1, f"{scheduler.get_last_lr()[0]:.3e}",
                        f"{train_loss:.4f}", f"{val_loss:.4f}",
                        f"{summary['acc_discard']:.4f}", f"{summary['acc_response']:.4f}",
                        f"{summary['acc_riichi']:.4f}", f"{summary['top3']:.4f}",
                        f"{summary['value_mae']:.4f}", f"{summary['tenpai_acc']:.4f}",
                        f"{summary['waits_f1']:.4f}", f"{samples_per_sec:.0f}",
                        f"{grad_norm:.4f}",
                    ])

                progress = step / max(1, total_steps)
                print(
                    f"[{step:>8,}/{total_steps:,} {progress:5.1%} "
                    f"{samples_per_sec:.0f} samples/s] "
                    f"train={train_loss:.4f} val={val_loss:.4f} | "
                    f"打牌={summary['acc_discard']:.3f} 応答={summary['acc_response']:.3f} "
                    f"立直={summary['acc_riichi']:.3f} | top3={summary['top3']:.3f} | "
                    f"value MAE={summary['value_mae']:.3f} waits F1={summary['waits_f1']:.3f} | "
                    f"LR={scheduler.get_last_lr()[0]:.2e}"
                )

                if val_loss < best_val:
                    best_val = val_loss
                    stall = 0
                    weights = model.state_dict()
                    atomic_save(weights, path_base)
                    # 【重要】凍結ベースラインも毎回書く。
                    # 学習終了時にだけ書いていると、数日かかる学習を途中で止めた場合に
                    # このファイルが存在せず、後段のパイプラインが進めなくなる。
                    atomic_save(weights, path_frozen)
                    atomic_write_json(
                        {"step": step, "epoch": epoch + 1, "val_loss": val_loss, **summary},
                        path_metrics,
                    )
                    print("   -> [Update] ベースポリシー + 凍結ベースラインを保存しました")
                else:
                    stall += 1
                    print(f"   -> 改善なし ({stall}/{patience})")

                # 再開用の学習状態 (最良かどうかに関わらず毎回上書きする)
                save_resume_state(step, epoch, best_val, stall)
                last_ckpt_at = time.time()

                if stall >= patience:
                    print(f"*** 早期終了: {step:,} ステップで打ち切り ***")
                    stop = True
                    break
        pbar.close()

    plot_training_history(history, out_path=path_curve)

    # 凍結ベースラインは検証のたびに書いているが、最後にもう一度そろえておく。
    # (以後の全実験の恒久的な比較基準。RL の rolling baseline とは別物)
    if os.path.exists(path_base):
        frozen = torch.load(path_base, map_location="cpu", weights_only=False)
        atomic_save(frozen, path_frozen)
        print(f" -> [Info] 凍結ベースラインを保存しました: {path_frozen}")

    # 死行チェック: 立直/ロン/ツモの重みノルムが他の行と同程度あるか。
    # 47 次元の旧アクション空間の添字を 54 次元ヘッドに使っていた事故の再発検知。
    #
    # 【空間ヘッドの場合 2026-08-31】policy_out という単一の行列は無くなり、
    # 打牌は policy_tile (conv)、それ以外の 17 手は policy_other (17, 1024) に分かれる。
    # 入力の次元が違うので打牌行とは直接比べられない。**17 手の中で相対比較する**。
    # 比べる相手が変わるので、その旨を印字して取り違えを防ぐ。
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
    args = ap.parse_args()

    if not os.path.exists(os.path.join(args.data, "train_dataset.h5")):
        raise SystemExit(
            f"データセットが見つかりません: {args.data}\n"
            "先に `python data_builder.py --out data_v4` を実行してください。"
        )
    # エポック数が未指定なら、総サンプル予算から逆算する。
    # 【重要】牌譜 18 万局のデータセットは 1 億サンプルあるので、
    # 「20 エポック」だと 21 億サンプル = 実測スループットで 26 日かかる。
    # 39M パラメータのモデルに対して 2.5 億サンプル程度が現実的な予算。
    if args.epochs is None:
        import h5py

        with h5py.File(os.path.join(args.data, "train_dataset.h5"), "r") as _f:
            n_train = _f["target_action"].shape[0]
        # 【--train-limit を必ず見ること 2026-08-31】ここを h5 の全行数のままにすると、
        # 池を絞ったときに **エポック数が実際の池に対して足りなくなる**。
        # 第十七段で実際に起きた: 池 1057 万に絞ったのに n_train は 1 億 574 万のままで
        # epochs = round(2.5億 / 1.057億) = 2。1 エポック 41,305 歩 x 2 = 82,610 歩となり、
        # --max-steps 97,656 に届かないまま打ち切られた。
        # 結果、同じ予算で比べるはずの 2 本が A 2,115 万 / B 2,500 万サンプルになり、
        # 「池の大きさ」と「予算」が混ざって実験が成立しなくなる。
        if args.train_limit:
            n_train = min(n_train, int(args.train_limit))
        args.epochs = max(1, round(args.max_samples / max(1, n_train)))
        print(
            f"train {n_train:,} サンプル / 予算 {args.max_samples:,} "
            f"-> エポック数を {args.epochs} に自動設定"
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
    )
