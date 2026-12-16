"""
特徴量 v2 の抽出器。**定義は 特征v2规格.md が唯一の出所** (ここと食い違えば仕様書に合わせて直す)。

v1 (feature_extractor.MahjongFeatureExtractor256) からの主な変更:
  * 牌面テンソルは逐牌の情報だけ (130, 34)。スカラーは条件ベクトル (66) へ移す
  * 空きチャネルを持たない。宝牌表示牌の分区・複数のチーの合算・壁/生張の 4 重複を直す
  * 可視枚数で鳴かれた捨て牌を二重に数えない
  * 振聴の 3 種 (現物 / 立直後の通過 / 同巡の通過) と、それに基づく筋
  * 自家の手牌効率 (shanten_fast による打牌候補ごとの向聴数・受け入れ)
  * 事件列は打牌だけでなく鳴き・立直宣言・ドラ表示を含む 128 手 (語彙 991)

入力の MahjongGameState には v2 用に次の情報が要る (feature_extractor.py の同名の欄):
  PlayerState.discard_called  捨て牌ごとに「鳴かれたか」
  PlayerState.meld_taken      副露ごとに「他家から取った牌」(暗槓は None)
  MahjongGameState.events     局内の事件列 (下の EV_* を参照)
事件列と捨て牌の数が合わなければ例外を送出する (追跡の不具合を黙って特徴に混ぜないため)。
"""

from __future__ import annotations

import numpy as np

from feature_extractor import DECISION_RESPONSE, MahjongGameState, parse_tile
from hand_efficiency import NOT_HELD, discard_efficiency, draw_efficiency
from shanten_fast import TERMINAL_AND_HONOR

FEATURE_VERSION = "v2"
NUM_CHANNELS = 130
NUM_TILES = 34
COND_DIM = 66
SEQ_LEN = 128
SEQ_PAD = 990
SEQ_VOCAB = 991

# 事件の種類 (MahjongGameState.events の各要素の先頭)
#   ("dora", None, 牌)                 宝牌表示牌が 1 枚めくられた (局の最初の表示牌も含む)
#   ("discard", 打者, 牌, ツモ切りか)
#   ("call", 鳴いた者, 牌, 種類)       種類は "chi" / "pon" / "minkan" / "kakan" / "ankan"
#   ("riichi", 宣言者, None, None)     宣言牌の打牌事件の直前に置く
EV_DORA, EV_DISCARD, EV_CALL, EV_RIICHI = "dora", "discard", "call", "riichi"
CALL_TYPE_ID = {"chi": 0, "pon": 1, "minkan": 2, "daiminkan": 2, "kakan": 3, "ankan": 4}

# --- 通道番号 ---
CH_HAND = 0            # 0..3
CH_RED = 4
CH_DORA1, CH_DORA2 = 5, 6
CH_DRAWN, CH_TARGET = 7, 8
CH_UNSEEN = 9          # 9..12
CH_DORA_IND_FIRST, CH_DORA_IND_KAN = 13, 14
CH_MELD = 15           # + 9 * rel
MELD_W = 9
CH_DISC = 51           # + 13 * rel
DISC_W = 13
CH_SAFE = 103          # + 6 * (rel - 1)
SAFE_W = 6
CH_NOCHANCE, CH_ONECHANCE, CH_SHONPAI = 121, 122, 123
CH_EFF_KEEP, CH_EFF_UKEIRE, CH_EFF_ACCEPT, CH_EFF_PON, CH_EFF_CHI, CH_EFF_WAIT = 124, 125, 126, 127, 128, 129

UKEIRE_SCALE = 1.0 / 16.0


def _channel_names() -> list[str]:
    names = [f"hand>={k}" for k in range(1, 4)] + ["hand=4", "red5", "dora>=1", "dora>=2", "drawn", "target"]
    names += ["unseen>=1", "unseen>=2", "unseen>=3", "unseen=4", "dora_ind_first", "dora_ind_kan"]
    for rel in range(4):
        names += [f"meld{rel}_chi{k}" for k in range(1, 5)]
        names += [f"meld{rel}_{x}" for x in ("pon", "ankan", "minkan_kakan", "taken", "red5")]
    for rel in range(4):
        names += [f"disc{rel}_>={k}" for k in range(1, 4)] + [f"disc{rel}_=4"]
        names += [f"disc{rel}_{x}" for x in ("tegiri", "tsumogiri", "riichi_tile", "after_riichi", "first6",
                                             "last_tegiri", "second_last_tegiri", "last3", "called")]
    for rel in range(1, 4):
        names += [f"safe{rel}_{x}" for x in ("genbutsu", "riichi_pass", "sameturn_pass", "suji", "half_suji", "no_suji")]
    names += ["no_chance", "one_chance", "shonpai_honor"]
    names += ["eff_keep_shanten", "eff_ukeire", "eff_accept", "eff_pon_improves", "eff_chi_improves", "eff_wait"]
    assert len(names) == NUM_CHANNELS, len(names)
    return names


CHANNEL_NAMES = _channel_names()
CHANNEL_SCALE = np.ones(NUM_CHANNELS, dtype=np.float32)
CHANNEL_SCALE[CH_EFF_UKEIRE] = UKEIRE_SCALE

# Schema 7 無損失ビットパック定義: 130 チャネルのうち非二値は 6 チャネルだけ
V2_COUNT_CHANNELS = (
    CH_DORA_IND_KAN,
    CH_MELD + 7,
    CH_MELD + MELD_W + 7,
    CH_MELD + 2 * MELD_W + 7,
    CH_MELD + 3 * MELD_W + 7,
    CH_EFF_UKEIRE,
)
assert V2_COUNT_CHANNELS == (14, 22, 31, 40, 49, 125)
V2_BIN_CHANNELS = tuple(c for c in range(NUM_CHANNELS) if c not in V2_COUNT_CHANNELS)
_V2_BIN_IDX = np.asarray(V2_BIN_CHANNELS, dtype=np.int64)
_V2_CNT_IDX = np.asarray(V2_COUNT_CHANNELS, dtype=np.int64)
assert bool((CHANNEL_SCALE[_V2_BIN_IDX] == 1.0).all())
_V2_BIN_N = len(V2_BIN_CHANNELS)  # 124
_V2_PACK_BYTES = (_V2_BIN_N + 7) // 8  # 16


def pack_state_v2(state_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(130, 34) または (N, 130, 34) uint8 -> (bin (..., 16, 34) uint8, cnt (..., 6, 34) uint8)。"""
    arr = np.asarray(state_u8, dtype=np.uint8)
    bin_part = arr[..., _V2_BIN_IDX, :]
    if (bin_part > 1).any():
        bad = [int(V2_BIN_CHANNELS[i]) for i in np.nonzero((bin_part > 1).any(axis=tuple(range(bin_part.ndim - 2)) + (-1,)))[0]]
        raise ValueError(f"二値チャネルに 2 以上の値がある: {bad}")
    packed = np.packbits(bin_part, axis=-2)
    cnt_part = arr[..., _V2_CNT_IDX, :].copy()
    return packed, cnt_part


def unpack_state_v2(bin_u8: np.ndarray, cnt_u8: np.ndarray) -> np.ndarray:
    """(bin (..., 16, 34), cnt (..., 6, 34)) uint8 -> (..., 130, 34) uint8。"""
    b = np.asarray(bin_u8, dtype=np.uint8)
    c = np.asarray(cnt_u8, dtype=np.uint8)
    lead = b.shape[:-2]
    out = np.zeros((*lead, NUM_CHANNELS, NUM_TILES), dtype=np.uint8)
    out[..., _V2_BIN_IDX, :] = np.unpackbits(b, axis=-2)[..., :_V2_BIN_N, :]
    out[..., _V2_CNT_IDX, :] = c
    return out


def unpack_to_model_input_v2(bin_u8: np.ndarray, cnt_u8: np.ndarray) -> np.ndarray:
    """Schema 7 の (bin, cnt) からモデル入力 (..., 130, 4, 9) float32 へ直接復元する。"""
    b = np.asarray(bin_u8, dtype=np.uint8)
    c = np.asarray(cnt_u8, dtype=np.uint8)
    lead = b.shape[:-2]
    out = np.zeros((*lead, NUM_CHANNELS, 36), dtype=np.float32)
    out[..., _V2_BIN_IDX, :34] = np.unpackbits(b, axis=-2)[..., :_V2_BIN_N, :]
    out[..., _V2_CNT_IDX, :34] = c.astype(np.float32) * CHANNEL_SCALE[_V2_CNT_IDX, None]
    return out.reshape(*lead, NUM_CHANNELS, 4, 9)


def _cond_names() -> list[str]:
    names = [f"round_wind_{w}" for w in "ESWN"] + [f"self_wind_{w}" for w in "ESWN"]
    names += ["honba", "kyotaku", "tiles_left", "all_last"]
    names += [f"score_rel{r}" for r in range(4)] + [f"rank{k}" for k in range(1, 5)]
    names += ["gap_above", "gap_below"]
    names += ["dec_discard", "dec_response", "dec_riichi"] + [f"target_from_rel{r}" for r in (1, 2, 3)]
    for rel in (1, 2, 3):
        names += [f"opp{rel}_{x}" for x in ("riichi", "after_riichi", "melds", "since_tegiri", "meld_dora",
                                            "frac_man", "frac_pin", "frac_sou", "discards")]
    names += ["self_riichi", "self_menzen", "self_dora", "self_melds"]
    names += ["shanten_regular", "shanten_chiitoi", "shanten_kokushi", "max_ukeire", "tenpai", "furiten", "wait_count"]
    assert len(names) == COND_DIM, len(names)
    return names


COND_NAMES = _cond_names()

# 筋の計算に使う添字 (1 色 9 枚、0 始まり)
_N = np.arange(9)


def dora_from_indicator(ind_id: int) -> int:
    if ind_id < 27:
        return ind_id + 1 if (ind_id % 9 != 8) else ind_id - 8
    if ind_id < 31:
        return ind_id + 1 if ind_id < 30 else 27
    return ind_id + 1 if ind_id < 33 else 31


def to_model_input(state_u8: np.ndarray) -> np.ndarray:
    """(..., 130, 34) uint8 -> (..., 130, 4, 9) float32。量子化を戻し、末尾 2 マスを 0 で補う。"""
    x = state_u8.astype(np.float32) * CHANNEL_SCALE[:, None]
    pad = np.zeros((*x.shape[:-1], 2), dtype=np.float32)
    return np.concatenate([x, pad], axis=-1).reshape(*x.shape[:-2], NUM_CHANNELS, 4, 9)


def _ids(tiles) -> list[int]:
    return [parse_tile(t)[0] for t in tiles]


def _counts(ids) -> np.ndarray:
    return np.bincount(np.asarray(ids, dtype=np.int64), minlength=34) if len(ids) else np.zeros(34, dtype=np.int64)


def pass_sets(gs: MahjongGameState):
    """絶対座席ごとの (現物, 立直後の通過, 同巡の通過) を (4, 34) bool で返す。

    応答決定 (DECISION_RESPONSE) で **最後の事件が打牌** のとき、その打牌が決定の対象で、
    まだ誰にも「通過」していない (応答の窓が開いている最中) ので通過には数えない。現物には数える。
    搶槓の応答では最後の事件は加槓なので、この除外は掛からない (直前の打牌は既に通過済み)。
    """
    gen = np.zeros((4, 34), dtype=bool)
    rpass = np.zeros((4, 34), dtype=bool)
    sturn = np.zeros((4, 34), dtype=bool)
    riichi_active = [False] * 4
    pending = [False] * 4
    events = gs.events
    last_discard = -1
    if gs.decision_type == DECISION_RESPONSE and events and events[-1][0] == EV_DISCARD:
        last_discard = len(events) - 1
    for i, ev in enumerate(events):
        kind = ev[0]
        if kind == EV_RIICHI:
            pending[ev[1]] = True
        elif kind == EV_DISCARD:
            actor = ev[1]
            t = parse_tile(ev[2])[0]
            gen[actor, t] = True
            sturn[actor, :] = False
            if i != last_discard:
                for p in range(4):
                    if p != actor:
                        sturn[p, t] = True
                        if riichi_active[p]:
                            rpass[p, t] = True
            if pending[actor]:
                pending[actor] = False
                riichi_active[actor] = True
    return gen, rpass, sturn


def _chiitoi_py(h: list[int]) -> int:
    """ライブラリの calculate_shanten_for_chiitoitsu_hand と同じ式 (1 手だけなので numpy を通さない)"""
    pairs = sum(1 for x in h if x >= 2)
    if pairs == 7:
        return -1
    kinds = sum(1 for x in h if x >= 1)
    return 6 - pairs + (7 - kinds if kinds < 7 else 0)


_TH = TERMINAL_AND_HONOR.tolist()


def _kokushi_py(h: list[int]) -> int:
    """ライブラリの calculate_shanten_for_kokushi_hand と同じ式"""
    th = [h[i] for i in _TH]
    return 13 - sum(1 for x in th if x) - (1 if any(x >= 2 for x in th) else 0)


# 【筋は表を引く 2026-09-16】1 色 9 枚の S は 9 ビット = 512 通りしかない。
# 以前は色ごとに numpy の小さな演算を重ねていて、抽出時間の 7% を占めていた
_POW2_9 = (1 << np.arange(9)).astype(np.int64)


def _build_suji_tables():
    two = np.zeros((512, 9), dtype=bool)
    half = np.zeros((512, 9), dtype=bool)
    for mask in range(512):
        ss = ((mask >> _N) & 1).astype(bool)
        up = np.zeros(9, dtype=bool)   # n+3 が S (n = 1..6)
        dn = np.zeros(9, dtype=bool)   # n-3 が S (n = 4..9)
        up[:6] = ss[3:]
        dn[3:] = ss[:6]
        two[mask] = np.where(_N <= 2, up, np.where(_N >= 6, dn, up & dn))
        half[mask] = np.where((_N >= 3) & (_N <= 5), up ^ dn, False)
    return two, half


_SUJI_TWO, _SUJI_HALF = _build_suji_tables()


def suji_masks_all(S_all: np.ndarray):
    """(k, 34) bool の S から (両筋, 片筋) を (k, 34) で返す。字牌は 0。"""
    k = S_all.shape[0]
    masks = S_all[:, :27].reshape(k, 3, 9).astype(np.int64) @ _POW2_9  # (k, 3)
    two = np.zeros((k, 34), dtype=bool)
    half = np.zeros((k, 34), dtype=bool)
    two[:, :27] = _SUJI_TWO[masks].reshape(k, 27)
    half[:, :27] = _SUJI_HALF[masks].reshape(k, 27)
    return two, half


def _build_ryanmen_shapes():
    """数牌 27 種それぞれを待つ両面搭子 (最大 2 種) の 2 枚の牌番号。無い枠は valid=False"""
    a = np.zeros((27, 2), dtype=np.int64)
    b = np.zeros((27, 2), dtype=np.int64)
    valid = np.zeros((27, 2), dtype=bool)
    for s in range(3):
        for n0 in range(9):
            t = 9 * s + n0
            n = n0 + 1
            if n <= 6:
                a[t, 0], b[t, 0], valid[t, 0] = t + 1, t + 2, True
            if n >= 4:
                a[t, 1], b[t, 1], valid[t, 1] = t - 2, t - 1, True
    return a, b, valid


_RM_A, _RM_B, _RM_VALID = _build_ryanmen_shapes()


def ryanmen_chance(visible: np.ndarray):
    """自家視点の可視枚数 (34,) から (壁 = no chance, one chance) を返す。"""
    maxv = np.maximum(visible[_RM_A], visible[_RM_B])
    blocked = ((maxv >= 4) | ~_RM_VALID).all(axis=1)
    thin = ((maxv >= 3) | ~_RM_VALID).all(axis=1)
    no = np.zeros(34, dtype=bool)
    one = np.zeros(34, dtype=bool)
    no[:27] = blocked
    one[:27] = thin & ~blocked
    return no, one


class FeatureExtractorV2:
    num_channels = NUM_CHANNELS
    cond_dim = COND_DIM
    seq_len = SEQ_LEN
    feature_version = FEATURE_VERSION

    def _extract_pre_eff(self, gs: MahjongGameState) -> dict:
        me = gs.self_seat
        T = np.zeros((NUM_CHANNELS, NUM_TILES), dtype=np.int32)
        players = gs.players

        # ---------------- 事件列と捨て牌の整合 ----------------
        n_disc_ev = [0, 0, 0, 0]
        for ev in gs.events:
            if ev[0] == EV_DISCARD:
                n_disc_ev[ev[1]] += 1
        for p in players:
            if n_disc_ev[p.seat] != len(p.discards):
                raise ValueError(f"事件列の打牌数 {n_disc_ev[p.seat]} と席 {p.seat} の捨て牌 {len(p.discards)} が合わない")

        # ---------------- 基本の枚数 ----------------
        hand_ids = []
        red_in_hand = 0
        for t in gs.closed_hand:
            tid, red = parse_tile(t)
            hand_ids.append(tid)
            if red:
                T[CH_RED, tid] = 1
                red_in_hand += 1
        H = _counts(hand_ids)

        dora_val = np.zeros(34, dtype=np.int64)
        ind_ids = _ids(gs.dora_indicators)
        for i in ind_ids:
            dora_val[dora_from_indicator(i)] += 1

        table = np.zeros(34, dtype=np.int64)  # 卓上に見えている枚数 (自家の手を除く)
        meld_counts = np.zeros((4, 34), dtype=np.int64)
        for p in players:
            called = list(getattr(p, "discard_called", []) or [])
            d_ids = _ids(p.discards)
            for k, tid in enumerate(d_ids):
                if not (k < len(called) and called[k]):
                    table[tid] += 1
            for meld in p.melds:
                for tid in _ids(meld):
                    meld_counts[p.seat, tid] += 1
        table += meld_counts.sum(axis=0)
        table += _counts(ind_ids)
        visible = table + H
        if (visible > 4).any():
            bad = np.nonzero(visible > 4)[0].tolist()
            raise ValueError(f"可視枚数が 4 を超える牌がある: {bad}")
        unseen = 4 - visible

        # ---------------- A. 自家と決定対象 ----------------
        for k in range(4):
            T[CH_HAND + k] = H >= (k + 1)
        T[CH_DORA1] = dora_val >= 1
        T[CH_DORA2] = dora_val >= 2
        if gs.drawn_tile is not None:
            T[CH_DRAWN, parse_tile(gs.drawn_tile)[0]] = 1
        if gs.last_action_tile is not None:
            T[CH_TARGET, parse_tile(gs.last_action_tile)[0]] = 1

        # ---------------- B. 未見枚数 ----------------
        for k in range(4):
            T[CH_UNSEEN + k] = unseen >= (k + 1)

        # ---------------- C. 宝牌表示牌 ----------------
        if ind_ids:
            T[CH_DORA_IND_FIRST, ind_ids[0]] = 1
            for i in ind_ids[1:]:
                T[CH_DORA_IND_KAN, i] += 1

        # ---------------- D. 四家の副露 ----------------
        meld_dora = [0, 0, 0, 0]
        for p in players:
            rel = (p.seat - me) % 4
            b = CH_MELD + MELD_W * rel
            taken = list(getattr(p, "meld_taken", []) or [])
            chi_k = 0
            for m_idx, meld in enumerate(p.melds):
                typ = p.meld_types[m_idx] if m_idx < len(p.meld_types) else "pon"
                parsed = [parse_tile(x) for x in meld]
                tids = [x[0] for x in parsed]
                if typ == "chi":
                    if chi_k < 4:
                        for tid in tids:
                            T[b + chi_k, tid] = 1
                    chi_k += 1
                elif typ == "pon":
                    T[b + 4, tids[0]] = 1
                elif typ == "ankan":
                    T[b + 5, tids[0]] = 1
                elif typ in ("minkan", "daiminkan", "kakan"):
                    T[b + 6, tids[0]] = 1
                for tid, red in parsed:
                    meld_dora[p.seat] += int(dora_val[tid]) + int(red)
                    if red:
                        T[b + 8, tid] = 1
                if m_idx < len(taken) and taken[m_idx] is not None:
                    T[b + 7, parse_tile(taken[m_idx])[0]] += 1

        # ---------------- E. 四家の捨て牌 ----------------
        for p in players:
            rel = (p.seat - me) % 4
            b = CH_DISC + DISC_W * rel
            d_ids = _ids(p.discards)
            if not d_ids:
                continue
            cnt = _counts(d_ids)
            for k in range(4):
                T[b + k] = cnt >= (k + 1)
            tsumo = [p.is_tsumogiri[k] if k < len(p.is_tsumogiri) else False for k in range(len(d_ids))]
            teg_idx = [k for k in range(len(d_ids)) if not tsumo[k]]
            for k, tid in enumerate(d_ids):
                T[b + (5 if tsumo[k] else 4), tid] = 1
            if p.is_riichi and 0 <= p.riichi_turn < len(d_ids):
                T[b + 6, d_ids[p.riichi_turn]] = 1
                for tid in d_ids[p.riichi_turn + 1 :]:
                    T[b + 7, tid] = 1
            for tid in d_ids[:6]:
                T[b + 8, tid] = 1
            if teg_idx:
                T[b + 9, d_ids[teg_idx[-1]]] = 1
            if len(teg_idx) >= 2:
                T[b + 10, d_ids[teg_idx[-2]]] = 1
            for tid in d_ids[-3:]:
                T[b + 11, tid] = 1
            called = list(getattr(p, "discard_called", []) or [])
            for k, tid in enumerate(d_ids):
                if k < len(called) and called[k]:
                    T[b + 12, tid] = 1

        # ---------------- F. 三家の安全度 ----------------
        gen, rpass, sturn = pass_sets(gs)
        S_all = gen | rpass | sturn
        two_all, half_all = suji_masks_all(S_all)
        for rel in (1, 2, 3):
            seat = (me + rel) % 4
            b = CH_SAFE + SAFE_W * (rel - 1)
            S = S_all[seat]
            two, half = two_all[seat], half_all[seat]
            T[b + 0] = gen[seat]
            T[b + 1] = rpass[seat] & ~gen[seat]
            T[b + 2] = sturn[seat] & ~gen[seat]
            T[b + 3] = two & ~S
            T[b + 4] = half & ~S
            nosuji = ~S & ~two & ~half
            nosuji[27:] = False
            T[b + 5] = nosuji

        # ---------------- G. 全局の両面可能性 ----------------
        no, one = ryanmen_chance(visible)
        T[CH_NOCHANCE] = no
        T[CH_ONECHANCE] = one
        shon = np.zeros(34, dtype=bool)
        shon[27:] = table[27:] == 0
        T[CH_SHONPAI] = shon

        # ---------------- H. 自家の手牌効率 (前処理) ----------------
        me_p = players[me]
        own_all = H + meld_counts[me]
        n_closed = int(H.sum())
        self_S = S_all[me]
        eff = {"shanten_regular": 1.0, "shanten_chiitoi": 1.0, "shanten_kokushi": 1.0,
               "max_ukeire": 0.0, "tenpai": 0.0, "furiten": 0.0, "wait_count": 0.0}
        extra: list[np.ndarray] = []
        owner: list[tuple[int, int]] = []
        if n_closed % 3 != 0 and n_closed > 0:
            extra = [H]
            if n_closed % 3 == 1 and n_closed >= 4:
                for t in range(34):
                    if own_all[t] >= 4:
                        continue
                    if H[t] >= 2:
                        row = H.copy()
                        row[t] -= 2
                        extra.append(row)
                        owner.append((CH_EFF_PON, t))
                    if t < 27:
                        n0 = t % 9
                        for a, c in ((1, 2), (-1, 1), (-2, -1)):
                            if 0 <= n0 + a <= 8 and 0 <= n0 + c <= 8 and H[t + a] >= 1 and H[t + c] >= 1:
                                row = H.copy()
                                row[t + a] -= 1
                                row[t + c] -= 1
                                extra.append(row)
                                owner.append((CH_EFF_CHI, t))
            if n_closed >= 13:
                hl = H.tolist()
                eff["shanten_chiitoi"] = _chiitoi_py(hl) / 6.0
                eff["shanten_kokushi"] = _kokushi_py(hl) / 13.0

        # ---------------- 条件ベクトル (効率欄以外) ----------------
        cv = np.zeros(COND_DIM, dtype=np.float32)
        cv[0 + gs.round_wind] = 1.0
        cv[4 + gs.self_wind] = 1.0
        cv[8] = min(gs.honba / 10.0, 1.0)
        cv[9] = min(gs.kyotaku / 5.0, 1.0)
        cv[10] = gs.tiles_left / 70.0
        cv[11] = 1.0 if gs.is_all_last else 0.0
        scores = [players[s].score for s in range(4)]
        for rel in range(4):
            cv[12 + rel] = (scores[(me + rel) % 4] - 25000) / 10000.0
        order = sorted(range(4), key=lambda s: (-scores[s], s))
        rank = order.index(me)
        cv[16 + rank] = 1.0
        if rank > 0:
            cv[20] = (scores[order[rank - 1]] - scores[me]) / 10000.0
        if rank < 3:
            cv[21] = (scores[me] - scores[order[rank + 1]]) / 10000.0
        cv[22 + int(gs.decision_type)] = 1.0
        if gs.last_action_actor is not None:
            r = (gs.last_action_actor - me) % 4
            if r != 0:
                cv[25 + r - 1] = 1.0
        for rel in (1, 2, 3):
            p = players[(me + rel) % 4]
            o = 28 + 9 * (rel - 1)
            nd = len(p.discards)
            cv[o + 0] = 1.0 if p.is_riichi else 0.0
            if p.is_riichi and p.riichi_turn >= 0:
                cv[o + 1] = max(0, nd - p.riichi_turn - 1) / 18.0
            cv[o + 2] = len(p.melds) / 4.0
            since = 0
            for k in range(nd - 1, -1, -1):
                if k < len(p.is_tsumogiri) and not p.is_tsumogiri[k]:
                    break
                since += 1
            cv[o + 3] = since / 18.0
            cv[o + 4] = meld_dora[p.seat] / 4.0
            if nd:
                d_ids = np.asarray(_ids(p.discards))
                for s in range(3):
                    cv[o + 5 + s] = float(((d_ids >= 9 * s) & (d_ids < 9 * s + 9)).sum()) / nd
            cv[o + 8] = nd / 24.0
        cv[55] = 1.0 if me_p.is_riichi else 0.0
        cv[56] = 1.0 if all(t == "ankan" for t in me_p.meld_types) else 0.0
        cv[57] = (float((H * dora_val).sum()) + red_in_hand + meld_dora[me]) / 4.0
        cv[58] = len(me_p.melds) / 4.0

        seq = encode_events(gs.events, me, SEQ_LEN)
        return {
            "T": T, "cv": cv, "seq": seq, "H": H, "unseen": unseen, "own_all": own_all,
            "self_S": self_S, "eff": eff, "extra": extra, "owner": owner, "n_closed": n_closed,
        }

    @staticmethod
    def _apply_discard_eff(pre: dict, after: np.ndarray, ukeire: np.ndarray,
                           acc: np.ndarray, sh_reg: int) -> None:
        T, eff, own_all, self_S = pre["T"], pre["eff"], pre["own_all"], pre["self_S"]
        held = after != NOT_HELD
        best = int(after[held].min())
        keep = held & (after == best)
        T[CH_EFF_KEEP] = keep
        T[CH_EFF_UKEIRE] = np.minimum(ukeire, 255)
        accept_union = acc[keep].any(axis=0) & (own_all < 4)
        T[CH_EFF_ACCEPT] = accept_union
        tenpai_discards = held & (after == 0)
        if tenpai_discards.any():
            waits_per_d = acc[tenpai_discards] & (own_all < 4)[None, :]
            T[CH_EFF_WAIT] = waits_per_d.any(axis=0)
            eff["tenpai"] = 1.0
            if all(bool((w_d & self_S).any()) for w_d in waits_per_d):
                eff["furiten"] = 1.0
        eff["max_ukeire"] = float(ukeire[keep].max()) / 40.0
        eff["shanten_regular"] = int(sh_reg) / 8.0

    @staticmethod
    def _apply_draw_eff(pre: dict, base: int, acc: np.ndarray, count: int,
                        extra_sh: np.ndarray) -> None:
        T, eff, self_S = pre["T"], pre["eff"], pre["self_S"]
        base = int(base)
        T[CH_EFF_ACCEPT] = acc
        eff["max_ukeire"] = float(count) / 40.0
        if base == 0:
            T[CH_EFF_WAIT] = acc
            eff["tenpai"] = 1.0
            eff["furiten"] = float((acc & self_S).any())
            eff["wait_count"] = float(count) / 12.0
        # 鳴いた後は必ず 1 枚切るため向聴は 0 未満にならない (base==0 での和了牌誤検知を防ぐ)
        if base > 0:
            for (ch, t), s in zip(pre["owner"], extra_sh):
                if int(s) < base:
                    T[ch, t] = 1
        eff["shanten_regular"] = base / 8.0

    @staticmethod
    def _finalize_cv(pre: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cv, eff = pre["cv"], pre["eff"]
        cv[59] = eff["shanten_regular"]
        cv[60] = eff["shanten_chiitoi"]
        cv[61] = eff["shanten_kokushi"]
        cv[62] = eff["max_ukeire"]
        cv[63] = eff["tenpai"]
        cv[64] = eff["furiten"]
        cv[65] = eff["wait_count"]
        state_u8 = np.clip(pre["T"], 0, 255).astype(np.uint8)
        return state_u8, cv, pre["seq"]

    def extract(self, gs: MahjongGameState, return_model_input: bool = True) -> dict:
        pre = self._extract_pre_eff(gs)
        n_closed = pre["n_closed"]
        if n_closed % 3 != 0 and n_closed > 0:
            menzen = np.array([True])
            extra_rows = np.stack(pre["extra"])
            if n_closed % 3 == 2:
                r = discard_efficiency(pre["H"][None], pre["unseen"][None], menzen, extra_regular_rows=extra_rows)
                self._apply_discard_eff(pre, r["after"][0], r["ukeire"][0], r["accept"][0], int(r["extra"][0]))
            else:
                r = draw_efficiency(pre["H"][None], pre["unseen"][None], menzen, pre["own_all"][None],
                                    extra_regular_rows=extra_rows)
                self._apply_draw_eff(pre, int(r["shanten"][0]), r["accept"][0], int(r["count"][0]), r["extra"][1:])
        state_u8, cv, seq = self._finalize_cv(pre)
        out = {"state_u8": state_u8, "cond_vec": cv, "seq_hist": seq}
        if return_model_input:
            out["state_2d"] = to_model_input(state_u8)
        return out


_BATCH_EXT = FeatureExtractorV2()


def extract_batch_v2(states: list[MahjongGameState]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """B 個の MahjongGameState から手牌効率の向聴計算を 1 回のバッチにまとめて抽出する。"""
    n = len(states)
    if n == 0:
        return (
            np.zeros((0, NUM_CHANNELS, 4, 9), dtype=np.float32),
            np.zeros((0, COND_DIM), dtype=np.float32),
            np.zeros((0, SEQ_LEN), dtype=np.int64),
        )
    pres = [_BATCH_EXT._extract_pre_eff(gs) for gs in states]
    disc_idx = [i for i, p in enumerate(pres) if p["n_closed"] > 0 and p["n_closed"] % 3 == 2]
    draw_idx = [i for i, p in enumerate(pres) if p["n_closed"] > 0 and p["n_closed"] % 3 == 1]

    if disc_idx:
        Hs = np.stack([pres[i]["H"] for i in disc_idx])
        Us = np.stack([pres[i]["unseen"] for i in disc_idx])
        mz = np.ones(len(disc_idx), dtype=bool)
        ex = np.stack([pres[i]["extra"][0] for i in disc_idx])
        r = discard_efficiency(Hs, Us, mz, extra_regular_rows=ex)
        for k, i in enumerate(disc_idx):
            _BATCH_EXT._apply_discard_eff(pres[i], r["after"][k], r["ukeire"][k], r["accept"][k], int(r["extra"][k]))

    if draw_idx:
        Hs = np.stack([pres[i]["H"] for i in draw_idx])
        Us = np.stack([pres[i]["unseen"] for i in draw_idx])
        OAs = np.stack([pres[i]["own_all"] for i in draw_idx])
        mz = np.ones(len(draw_idx), dtype=bool)
        ex_list, slices = [], []
        off = 0
        for i in draw_idx:
            rows = pres[i]["extra"]
            ex_list.extend(rows)
            slices.append((off, off + len(rows)))
            off += len(rows)
        ex = np.stack(ex_list)
        r = draw_efficiency(Hs, Us, mz, OAs, extra_regular_rows=ex)
        for k, i in enumerate(draw_idx):
            s0, s1 = slices[k]
            _BATCH_EXT._apply_draw_eff(pres[i], int(r["shanten"][k]), r["accept"][k],
                                       int(r["count"][k]), r["extra"][s0 + 1 : s1])

    u8s = np.empty((n, NUM_CHANNELS, NUM_TILES), dtype=np.uint8)
    cvs = np.empty((n, COND_DIM), dtype=np.float32)
    sqs = np.empty((n, SEQ_LEN), dtype=np.int64)
    for i, pre in enumerate(pres):
        u8s[i], cvs[i], sqs[i] = _BATCH_EXT._finalize_cv(pre)
    return to_model_input(u8s), cvs, sqs


def encode_event(ev, self_seat: int) -> int:
    kind = ev[0]
    if kind == EV_DISCARD:
        return parse_tile(ev[2])[0] * 8 + ((ev[1] - self_seat) % 4) * 2 + (0 if ev[3] else 1)
    if kind == EV_CALL:
        return 272 + CALL_TYPE_ID[ev[3]] * 136 + parse_tile(ev[2])[0] * 4 + (ev[1] - self_seat) % 4
    if kind == EV_RIICHI:
        return 952 + (ev[1] - self_seat) % 4
    if kind == EV_DORA:
        return 956 + parse_tile(ev[2])[0]
    raise ValueError(f"未知の事件: {ev!r}")


def encode_events(events, self_seat: int, max_len: int = SEQ_LEN) -> np.ndarray:
    seq = np.full(max_len, SEQ_PAD, dtype=np.int64)
    recent = events[-max_len:]
    for i, ev in enumerate(recent):
        seq[i] = encode_event(ev, self_seat)
    return seq
