"""花色 (萬/筒/索) の置換に関する道具。**依存を軽く保つ** ための独立モジュール。

supervised_trainer にも同等の実装があるが、あちらは h5py / matplotlib を引くので
評価ループから import できない。ここは numpy と torch だけに依存する。

【何に使うか 2026-08-31】
第二十九章 第 6 項 (等変を構造に入れる) の前に、**出力を 6 通りの置換で対称化する**
という安い方法で同じものが取れるかを測る。
厳密に等変なモデルは定義により 6 通りすべてに同じ出力を返すので、
対称化して得られる伸びは等変化の収益の見積もりになる。

val 8 万件での実測 (symmetrize_probe.py):
    打牌 0.7670 -> 0.7698  (+0.0028、McNemar z=4.33)
    立直 0.8579 -> 0.8648  (+0.0069、z=2.25)
第二十二章の換算で打牌 +0.0028 ≒ 平均順位 -0.039。
**確認済みのどの改善 (-0.017) よりも大きい。** ただし換算は換算なので、
対局で直接測るまでは結論にしない。
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

SEQ_PAD_TOKEN = 272          # v1 のパディングトークン (v2 は 990)
SEQ_PAD_TOKEN_V2 = 990
RED_CHANNEL_BASE = 4         # チャネル 4/5/6 = 赤5m/赤5p/赤5s
COND_SUIT_FRAC_V2 = (33, 42, 51)

ALL_PERMS = [np.array(p, dtype=np.int64) for p in itertools.permutations(range(3))]


def suit_permutation_tables(perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """forward[新しい牌 id] = 元の牌 id / inverse[元の牌 id] = 新しい牌 id。"""
    forward = np.arange(34, dtype=np.int64)
    for new_suit in range(3):
        old_suit = int(perm[new_suit])
        forward[new_suit * 9:new_suit * 9 + 9] = np.arange(old_suit * 9, old_suit * 9 + 9)
    inverse = np.empty(34, dtype=np.int64)
    inverse[forward] = np.arange(34, dtype=np.int64)
    return forward, inverse


def permute_inputs(state_2d: torch.Tensor, seq: torch.Tensor, perm: np.ndarray,
                   cond_vec: torch.Tensor | None = None):
    """v1 (256ch) / v2 (130ch) 両対応で花色置換する。cond_vec が渡されれば v2 時は併せて置換する。"""
    forward, inverse = suit_permutation_tables(perm)
    is_v2 = state_2d.shape[1] == 130
    st = state_2d.clone()
    perm_t = torch.from_numpy(perm.copy()).to(state_2d.device)
    st[:, :, :3, :] = state_2d[:, :, perm_t, :]
    if not is_v2:
        # v1 の赤ドラはチャネル番号自体が花色なので、行の置換とは逆向きに付け替える
        red = st[:, RED_CHANNEL_BASE:RED_CHANNEL_BASE + 3].clone()
        for old_suit in range(3):
            new_suit = int(inverse[old_suit * 9]) // 9
            st[:, RED_CHANNEL_BASE + new_suit] = red[:, old_suit]

    inv_t = torch.from_numpy(inverse).to(seq.device)
    if is_v2:
        sq = seq.clone()
        disc = seq < 272
        call = (seq >= 272) & (seq < 952)
        dora = (seq >= 956) & (seq < 990)
        if disc.any():
            td = seq[disc]
            sq[disc] = inv_t[torch.div(td, 8, rounding_mode="floor")] * 8 + (td % 8)
        if call.any():
            x = seq[call] - 272
            rest = x % 136
            sq[call] = (272 + torch.div(x, 136, rounding_mode="floor") * 136
                        + inv_t[torch.div(rest, 4, rounding_mode="floor")] * 4 + (rest % 4))
        if dora.any():
            sq[dora] = 956 + inv_t[seq[dora] - 956]
    else:
        pad = seq == SEQ_PAD_TOKEN
        tile = torch.div(seq, 8, rounding_mode="floor").clamp(0, 33)
        rest = seq - tile * 8
        sq = torch.where(pad, seq, inv_t[tile] * 8 + rest)

    if cond_vec is None:
        return st, sq, forward, inverse

    cv = cond_vec.clone()
    if is_v2 and cond_vec.shape[1] == 66:
        for o in COND_SUIT_FRAC_V2:
            cv[:, o:o + 3] = cond_vec[:, o + perm_t]
    return st, cv, sq, forward, inverse


def unpermute_logits(p: torch.Tensor, inverse: np.ndarray) -> torch.Tensor:
    """置換した入力で得た 54 次元 logit を、元の牌の並びに戻す。"""
    out = p.clone()
    inv_t = torch.from_numpy(inverse).to(p.device)
    out[:, :34] = p[:, inv_t]
    red_dst = torch.tensor([34 + int(inverse[s * 9]) // 9 for s in range(3)], device=p.device)
    out[:, 34:37] = p[:, red_dst]
    return out


@torch.no_grad()
def symmetrized_logits(forward_fn, state_2d, cond_vec, seq, legal_mask,
                       floor: float = -60.0) -> torch.Tensor:
    """6 通りの花色置換で出力を平均し、log 確率として返す。

    合法手マスクは **元の並びに戻してから** 掛ける。置換後の並びで掛けると
    どの手が合法かを取り違える。
    戻り値を log にしてあるのは、呼び出し側が今までどおり
    `+ (1-mask)*-1e9` してから argmax / サンプリングできるようにするため。
    floor で下限を切るのは、log(0) の -inf が Gumbel サンプリングで NaN を生むから。
    """
    probs = None
    for perm in ALL_PERMS:
        if (perm == np.arange(3)).all():
            p = forward_fn(state_2d, cond_vec, seq)
        else:
            st, cv, sq, _fwd, inv = permute_inputs(state_2d, seq, perm, cond_vec=cond_vec)
            p = forward_fn(st, cv, sq)
            p = unpermute_logits(p, inv)
        q = torch.softmax(p.float() + (1.0 - legal_mask) * -1e9, dim=-1)
        probs = q if probs is None else probs + q
    probs = probs / len(ALL_PERMS)
    return torch.log(probs.clamp_min(1e-30)).clamp_min(floor)
