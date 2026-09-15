"""
自家手牌の効率 (牌効) —— 特徴量 v2 の一部。すべて shanten_fast.shanten_batch を 1 回呼ぶだけで求める。

用語:
  門前部分  副露を除いた手の牌 (副露がある手も門前部分だけを渡す。副露牌を混ぜると
            mjai_parser.waits_of_hand のように塔子を誤って組んでしまう)
  未見枚数  4 - 自分から見えている枚数 (自分の手・全員の副露・全員の河・ドラ表示牌)
  受け入れ  引けば向聴数が下がる牌。その未見枚数の合計が受け入れ枚数

関数はすべて B 個の局面をまとめて受け取る (対局評価では 32 卓分を一度に計算するため)。
"""

from __future__ import annotations

import numpy as np

from shanten_fast import shanten_batch

NOT_HELD = 99  # 持っていない牌を打った後の向聴数 (無効) を表す値


def _eye34():
    return np.eye(34, dtype=np.int64)


def _extra(extra_regular_rows):
    if extra_regular_rows is None:
        return np.zeros((0, 34), dtype=np.int64)
    return np.asarray(extra_regular_rows, dtype=np.int64).reshape(-1, 34)


def discard_efficiency(closed: np.ndarray, unseen: np.ndarray, menzen: np.ndarray, extra_regular_rows=None):
    """3n+2 枚の門前部分 (打牌の直前) について、打牌候補ごとの向聴数と受け入れ枚数を求める。

    closed (B, 34) int / unseen (B, 34) int (0..4) / menzen (B,) bool
    extra_regular_rows (E, 34) を渡すと、その行の **一般形だけ** の向聴数も同じ 1 回の計算に相乗りさせて
    返り値の "extra" (E,) に入れる。numpy の小さな呼び出しは 1 回 100 us 以上の固定費がかかるため
    (2026-09-16 実測)、特徴量の抽出はここに全部まとめる。
    返り値 dict:
      shanten      (B,)     いまの手 (3n+2 枚) の向聴数
      after        (B, 34)  牌 t を打った後の向聴数。持っていなければ NOT_HELD
      ukeire       (B, 34)  牌 t を打った後の受け入れ枚数 (未見枚数で数える)。持っていなければ 0
      accept       (B, 34, 34) bool  [b, t, u] = t を打って u を引くと向聴数が下がる
      extra        (E,)     extra_regular_rows の一般形の向聴数
    """
    closed = np.asarray(closed, dtype=np.int64)
    unseen = np.asarray(unseen, dtype=np.int64)
    menzen = np.asarray(menzen, dtype=bool)
    B = closed.shape[0]
    eye = _eye34()

    b_idx, t_idx = np.nonzero(closed > 0)  # 打牌候補 (持っている牌の種類)
    after_hand = closed[b_idx] - eye[t_idx]  # (R, 34)  R = 候補の総数
    R = len(b_idx)
    drawn = after_hand[:, None, :] + eye[None, :, :]  # (R, 34, 34)
    ok = (after_hand < 4)  # (R, 34) 5 枚目は引けない
    rows_draw = drawn[ok]  # (D, 34)
    D = len(rows_draw)
    ext = _extra(extra_regular_rows)

    all_rows = np.concatenate([closed, after_hand, rows_draw, ext], axis=0)
    all_menzen = np.concatenate([menzen, menzen[b_idx], np.repeat(menzen[b_idx], 34)[ok.reshape(-1)],
                                 np.zeros(len(ext), dtype=bool)])
    sh = shanten_batch(all_rows, all_menzen, all_menzen, check=False).astype(np.int16)

    base = sh[:B]
    sh_after = sh[B : B + R]
    sh_draw = np.full((R, 34), 127, dtype=np.int16)
    sh_draw[ok] = sh[B + R : B + R + D]

    acc = sh_draw < sh_after[:, None]  # (R, 34)
    after = np.full((B, 34), NOT_HELD, dtype=np.int16)
    after[b_idx, t_idx] = sh_after
    accept = np.zeros((B, 34, 34), dtype=bool)
    accept[b_idx, t_idx] = acc
    ukeire = np.zeros((B, 34), dtype=np.int64)
    ukeire[b_idx, t_idx] = (acc * unseen[b_idx]).sum(axis=1)
    return {"shanten": base, "after": after, "ukeire": ukeire, "accept": accept,
            "extra": sh[B + R + D :]}


def draw_efficiency(closed: np.ndarray, unseen: np.ndarray, menzen: np.ndarray, own_all: np.ndarray | None = None,
                    extra_regular_rows=None):
    """3n+1 枚の門前部分 (他家の打牌を待っている状態) の向聴数・受け入れ・待ち。

    own_all (B, 34) を渡すと、自分が 4 枚すべてを持っている (手+副露) 牌は待ち・受け入れから除く
    (未見枚数が 0 なので枚数には元々効かないが、「形の上の待ち」の印からも除くため)。
    返り値 dict:
      shanten  (B,)
      accept   (B, 34) bool  引けば向聴数が下がる牌 (聴牌なら = 和了牌 = 待ち)
      count    (B,)    受け入れ枚数 (未見枚数)
    """
    closed = np.asarray(closed, dtype=np.int64)
    unseen = np.asarray(unseen, dtype=np.int64)
    menzen = np.asarray(menzen, dtype=bool)
    B = closed.shape[0]
    eye = _eye34()
    drawn = closed[:, None, :] + eye[None, :, :]  # (B, 34, 34)
    ok = closed < 4
    if own_all is not None:
        ok = ok & (np.asarray(own_all) < 4)
    ext = _extra(extra_regular_rows)
    D = int(ok.sum())
    rows = np.concatenate([closed, drawn[ok], ext], axis=0)
    mz = np.concatenate([menzen, np.repeat(menzen, 34)[ok.reshape(-1)], np.zeros(len(ext), dtype=bool)])
    sh = shanten_batch(rows, mz, mz, check=False).astype(np.int16)
    base = sh[:B]
    sd = np.full((B, 34), 127, dtype=np.int16)
    sd[ok] = sh[B : B + D]
    accept = sd < base[:, None]
    return {"shanten": base, "accept": accept, "count": (accept * unseen).sum(axis=1),
            "extra": sh[B + D :]}
