"""
高速な向聴数計算 (mahjong ライブラリ 2.0.0 の Shanten と **完全に同じ値** を返す)

【なぜ作るか 2026-09-16】
特徴量 v2 に自家手牌の効率 (打牌ごとの向聴数と受け入れ枚数) を入れる。
1 サンプルあたり向聴数を 135〜476 回求める必要があり、ライブラリ (純 Python の深さ優先探索、
1 回 56 us) では 1 サンプル 7.5〜27 ms かかって v5 の構築が 8.5 時間 → 100 時間を超える。

【方式】ライブラリの探索は数牌を 0..26 の順に走査し、分岐は **同じ色の中しか見ない**
(i < 7 などの境界判定があるため)。したがって全体の葉の集合は、色ごとの葉の集合の直積になる。
さらに葉での評価式は色ごとの加算量と論理和だけで書ける:

    f = 8 - min(V, M + [P>=1] + 4) + Q
      V = Σ(2m + t + p)      M = Σm (初期面子と字牌の刻子を含む)     P = Σp
      Q = [P == 0 かつ 4 枚持ちの牌がある かつ 孤立牌が全て 4 枚持ちの牌]

(ライブラリの `ret = 8 - 2M - T - P`、面子候補 > 4 の補正、四枚持ちの補正を整理したもの。
 導出は下の `_combine` の注記を参照。)
そこで色ごとに「9 枚の枚数 → 葉の要約 (v, m, pp, c) のパレート前線」を 5^9 通りについて前計算し、
実行時は 3 色の前線の直積 (高々 K^3) を numpy でまとめて評価する。
字牌の雀頭数え・字牌の四枚持ち (jidahai) の下限、七対子・国士もライブラリと同じ式。

正しさは test_shanten_fast.py でライブラリと突き合わせる (1 件の不一致も許さない)。
表はソースの摘要つきで shanten_tables.npz に保存し、摘要が違えば作り直す。
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import os

import numpy as np

_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shanten_tables.npz")
_POW5 = (5 ** np.arange(9)).astype(np.int64)
TERMINAL_AND_HONOR = np.array([0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33])

# 孤立牌の分類 (小さいほど f を下げる側。合成は単調)
C_KILLER = 0  # 4 枚持ちでない牌を孤立させた → Q は必ず 0
C_NEUTRAL = 1  # 孤立牌なし
C_TRIGGER = 2  # 孤立牌が全て 4 枚持ちの牌

# 合成 (論理和) 用のビット: 雀頭あり / killer あり / trigger あり
BIT_PP, BIT_KILLER, BIT_TRIGGER = 1, 2, 4


# ==========================================================================
# 表の構築: ライブラリの _RegularShanten._run を 1 色分に切り出した写し
# ==========================================================================
def _suit_leaves(counts9) -> set[tuple[int, int, int, int]]:
    """1 色 (9 枚分の枚数) についてライブラリと同じ分岐で探索し、葉 (m, t, p, 孤立ビット) の集合を返す。"""
    tiles = list(counts9) + [0, 0, 0]
    st = [0, 0, 0, 0]  # 面子, 塔子, 対子, 孤立ビット
    leaves: set[tuple[int, int, int, int]] = set()

    def run(depth: int) -> None:
        while depth < 9 and not tiles[depth]:
            depth += 1
        if depth >= 9:
            leaves.add((st[0], st[1], st[2], st[3]))
            return
        i = depth

        def set_(d, s):
            tiles[depth] -= 3 * s
            st[0] += s

        def pair(s):
            tiles[depth] -= 2 * s
            st[2] += s

        def shuntsu(s):
            tiles[depth] -= s
            tiles[depth + 1] -= s
            tiles[depth + 2] -= s
            st[0] += s

        def tatsu1(s):
            tiles[depth] -= s
            tiles[depth + 1] -= s
            st[1] += s

        def tatsu2(s):
            tiles[depth] -= s
            tiles[depth + 2] -= s
            st[1] += s

        def iso(s):
            tiles[depth] -= s
            if s > 0:
                st[3] |= 1 << depth
            else:
                st[3] &= ~(1 << depth)

        if tiles[depth] == 4:
            set_(depth, 1)
            if i < 7 and tiles[depth + 2]:
                if tiles[depth + 1]:
                    shuntsu(1)
                    run(depth + 1)
                    shuntsu(-1)
                tatsu2(1)
                run(depth + 1)
                tatsu2(-1)
            if i < 8 and tiles[depth + 1]:
                tatsu1(1)
                run(depth + 1)
                tatsu1(-1)
            iso(1)
            run(depth + 1)
            iso(-1)
            set_(depth, -1)
            pair(1)
            if i < 7 and tiles[depth + 2]:
                if tiles[depth + 1]:
                    shuntsu(1)
                    run(depth)
                    shuntsu(-1)
                tatsu2(1)
                run(depth + 1)
                tatsu2(-1)
            if i < 8 and tiles[depth + 1]:
                tatsu1(1)
                run(depth + 1)
                tatsu1(-1)
            pair(-1)

        if tiles[depth] == 3:
            set_(depth, 1)
            run(depth + 1)
            set_(depth, -1)
            pair(1)
            if i < 7 and tiles[depth + 1] and tiles[depth + 2]:
                shuntsu(1)
                run(depth + 1)
                shuntsu(-1)
            else:
                if i < 7 and tiles[depth + 2]:
                    tatsu2(1)
                    run(depth + 1)
                    tatsu2(-1)
                if i < 8 and tiles[depth + 1]:
                    tatsu1(1)
                    run(depth + 1)
                    tatsu1(-1)
            pair(-1)
            if i < 7 and tiles[depth + 2] >= 2 and tiles[depth + 1] >= 2:
                shuntsu(2)
                run(depth)
                shuntsu(-2)

        if tiles[depth] == 2:
            pair(1)
            run(depth + 1)
            pair(-1)
            if i < 7 and tiles[depth + 2] and tiles[depth + 1]:
                shuntsu(1)
                run(depth)
                shuntsu(-1)

        if tiles[depth] == 1:
            if i < 6 and tiles[depth + 1] == 1 and tiles[depth + 2] and tiles[depth + 3] != 4:
                shuntsu(1)
                run(depth + 2)
                shuntsu(-1)
            else:
                iso(1)
                run(depth + 1)
                iso(-1)
                if i < 7 and tiles[depth + 2]:
                    if tiles[depth + 1]:
                        shuntsu(1)
                        run(depth + 1)
                        shuntsu(-1)
                    tatsu2(1)
                    run(depth + 1)
                    tatsu2(-1)
                if i < 8 and tiles[depth + 1]:
                    tatsu1(1)
                    run(depth + 1)
                    tatsu1(-1)

    run(0)
    return leaves


def _suit_front(counts9) -> list[tuple[int, int, int, int]]:
    """葉を (v=2m+t+p, m, pp=[p>=1], c) に要約し、支配されるものを除いた前線を返す。

    a が b を支配する条件: v_a>=v_b かつ m_a>=m_b かつ pp_a>=pp_b かつ c_a<=c_b。
    f = 8 - min(V, M+[P>=1]+4) + Q は V・M・[P>=1] について非増加、c の合成
    (killer が吸収、次に trigger) について非減少なので、支配された葉はどの文脈でも最小値を与えない。
    """
    four_mask = 0
    for k in range(9):
        if counts9[k] == 4:
            four_mask |= 1 << k
    summaries = set()
    for m, t, p, iso in _suit_leaves(counts9):
        if iso == 0:
            c = C_NEUTRAL
        elif iso & ~four_mask:
            c = C_KILLER
        else:
            c = C_TRIGGER
        summaries.add((2 * m + t + p, m, 1 if p else 0, c))
    front = []
    for a in summaries:
        dominated = False
        for b in summaries:
            if b != a and b[0] >= a[0] and b[1] >= a[1] and b[2] >= a[2] and b[3] <= a[3]:
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(reverse=True)
    return front


def _source_digest() -> str:
    src = inspect.getsource(_suit_leaves) + inspect.getsource(_suit_front)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def build_tables(path: str = _TABLE_PATH) -> dict:
    """5^9 通りの色の枚数それぞれについて前線を求め、npz に保存する (数十秒〜数分)。"""
    keys = []
    fronts = []
    for combo in itertools.product(range(5), repeat=9):
        if sum(combo) > 14:
            continue
        keys.append(int(np.dot(combo, _POW5)))
        fronts.append(_suit_front(combo))
    kmax = max(len(f) for f in fronts)
    rows = len(fronts)
    # 空き枠は v を大きく負にして、どの組合せでも最小値を与えないようにする
    v = np.full((rows, kmax), -64, dtype=np.int8)
    m = np.zeros((rows, kmax), dtype=np.int8)
    pp = np.zeros((rows, kmax), dtype=np.int8)
    c = np.full((rows, kmax), C_NEUTRAL, dtype=np.int8)
    for r, front in enumerate(fronts):
        for j, (fv, fm, fp, fc) in enumerate(front):
            v[r, j], m[r, j], pp[r, j], c[r, j] = fv, fm, fp, fc
    index = np.full(5**9, -1, dtype=np.int32)
    index[np.array(keys, dtype=np.int64)] = np.arange(rows, dtype=np.int32)
    tables = {"index": index, "v": v, "m": m, "pp": pp, "c": c, "digest": np.array(_source_digest())}
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, **tables)
    import time as _time
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return tables
        except PermissionError:
            if os.path.exists(path):
                try:
                    with np.load(path) as z:
                        if str(z["digest"]) == _source_digest():
                            try:
                                os.remove(tmp)
                            except OSError:
                                pass
                            return tables
                except Exception:
                    pass
            if attempt == 4:
                raise
            _time.sleep(0.5 * (attempt + 1))
    return tables


_TABLES: dict | None = None


def _tables() -> dict:
    global _TABLES
    if _TABLES is None:
        tables = None
        if os.path.exists(_TABLE_PATH):
            with np.load(_TABLE_PATH) as z:
                if str(z["digest"]) == _source_digest():
                    tables = {k: z[k] for k in ("index", "v", "m", "pp", "c")}
        if tables is None:
            tables = build_tables()
        # 実行時に使う派生配列 (ファイルには保存しない)
        tables["v16"] = tables["v"].astype(np.int16)
        tables["m16"] = tables["m"].astype(np.int16)
        c = tables["c"]
        tables["bits"] = (
            tables["pp"].astype(np.uint8) * BIT_PP
            | (c == C_KILLER).astype(np.uint8) * BIT_KILLER
            | (c == C_TRIGGER).astype(np.uint8) * BIT_TRIGGER
        ).astype(np.uint8)
        tables["width"] = (tables["v"] > -64).sum(axis=1).astype(np.int64)
        _TABLES = tables
    return _TABLES


# ==========================================================================
# 実行時の計算
# ==========================================================================
def _regular(counts: np.ndarray, _ablate: str | None = None) -> np.ndarray:
    """一般形の向聴数 (N,)。counts は (N, 34) の int、各行の合計は 3 の倍数でないこと。

    _ablate は試験専用: "Q" で四枚持ちの補正を、"J" で字牌四枚の下限を外す。
    試験がこの二つの経路を実際に通っている (外すと不一致が出る) ことを確かめるために使う。
    """
    tb = _tables()
    n = counts.shape[0]
    total = counts.sum(axis=1)
    init_m = (14 - total) // 3

    # 字牌: 刻子 (3 枚/4 枚) は面子、2 枚は対子、1 枚/4 枚は孤立ビット
    hon = counts[:, 27:34]
    h_m = (hon >= 3).sum(axis=1)
    h_p = (hon == 2).sum(axis=1)
    h_single = (hon == 1).any(axis=1)
    h_four = (hon == 4).any(axis=1)
    h_c = np.where(h_single, C_KILLER, np.where(h_four, C_TRIGGER, C_NEUTRAL))
    jidahai = (hon == 4).sum(axis=1)
    jidahai = np.where((jidahai > 0) & (total % 3 == 2), jidahai - 1, jidahai)
    four_any = (counts[:, :27] == 4).any(axis=1) | (h_four & ~h_single)

    rows = [tb["index"][counts[:, 9 * s : 9 * s + 9].astype(np.int64) @ _POW5] for s in range(3)]
    base_v = (2 * (h_m + init_m) + h_p).astype(np.int16)
    base_m = (h_m + init_m).astype(np.int16)
    base_bits = ((h_p > 0) * BIT_PP | (h_c == C_KILLER) * BIT_KILLER | (h_c == C_TRIGGER) * BIT_TRIGGER).astype(np.uint8)

    # 【幅ごとに分けて計算する 2026-09-16 実測】前線の最大幅は 6 だが、打牌候補の受け入れで
    # 実際に並ぶ行の 95% は 3 色とも幅 2 以下 (直積 8 通り)。全行を幅 6 に揃えると 216 通りを
    # 計算することになり、1 行 3.9 us かかっていた。行ごとの最大幅で束ねて、その幅だけ切り出す。
    wmax = np.maximum(np.maximum(tb["width"][rows[0]], tb["width"][rows[1]]), tb["width"][rows[2]])
    best = np.empty(n, dtype=np.int16)
    present = np.nonzero(np.bincount(wmax, minlength=8))[0]
    for W in present:
        sel = np.nonzero(wmax == W)[0] if len(present) > 1 else slice(None)
        r0, r1, r2 = rows[0][sel], rows[1][sel], rows[2][sel]
        k = len(r0)
        v0, v1, v2 = tb["v16"][r0, :W], tb["v16"][r1, :W], tb["v16"][r2, :W]
        m0, m1, m2 = tb["m16"][r0, :W], tb["m16"][r1, :W], tb["m16"][r2, :W]
        b0, b1, b2 = tb["bits"][r0, :W], tb["bits"][r1, :W], tb["bits"][r2, :W]
        # 3 色の直積を (k, W^3) に平らに並べる (葉の要約は加算と論理和だけで合成できる)
        V = ((v0[:, :, None] + v1[:, None, :]).reshape(k, -1)[:, :, None] + v2[:, None, :]).reshape(k, -1)
        V += base_v[sel][:, None]
        M = ((m0[:, :, None] + m1[:, None, :]).reshape(k, -1)[:, :, None] + m2[:, None, :]).reshape(k, -1)
        M += base_m[sel][:, None]
        Bt = ((b0[:, :, None] | b1[:, None, :]).reshape(k, -1)[:, :, None] | b2[:, None, :]).reshape(k, -1)
        Bt |= base_bits[sel][:, None]
        f = 8 - np.minimum(V, M + (Bt & BIT_PP) + 4)
        fa = four_any[sel]
        if _ablate != "Q" and fa.any():
            # Q = 雀頭なし かつ killer なし かつ trigger あり かつ 4 枚持ちの牌がある
            f += ((Bt & (BIT_PP | BIT_KILLER | BIT_TRIGGER)) == BIT_TRIGGER) & fa[:, None]
        best[sel] = f.min(axis=1)
    best = np.minimum(best, 8)
    if _ablate == "J":
        jidahai = np.zeros_like(jidahai)
    # 字牌の四枚持ちによる下限 (和了 -1 は除く)。単調なので最小値の後に掛けてよい
    return np.where(best == -1, best, np.maximum(best, jidahai)).astype(np.int8)


def _chiitoitsu(counts: np.ndarray) -> np.ndarray:
    pairs = (counts >= 2).sum(axis=1)
    kinds = (counts >= 1).sum(axis=1)
    s = 6 - pairs + np.maximum(0, 7 - kinds)
    return np.where(pairs == 7, -1, s).astype(np.int8)


def _kokushi(counts: np.ndarray) -> np.ndarray:
    th = counts[:, TERMINAL_AND_HONOR]
    return (13 - (th != 0).sum(axis=1) - (th >= 2).any(axis=1)).astype(np.int8)


def shanten_batch(
    counts: np.ndarray, use_chiitoitsu: bool | np.ndarray = True, use_kokushi: bool | np.ndarray = True,
    check: bool = True, _ablate: str | None = None,
) -> np.ndarray:
    """(N, 34) の門前部分の枚数から向聴数 (N,) int8 を返す。ライブラリの calculate_shanten と同値。

    副露がある手は **門前部分だけ** を渡す (初期面子数は枚数から決まる)。
    七対子・国士は合計 13 枚以上のときだけ考慮する (ライブラリと同じ)。
    """
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != 34:
        raise ValueError(f"counts の形が (N, 34) ではありません: {counts.shape}")
    if counts.shape[0] == 0:
        return np.zeros(0, dtype=np.int8)
    total = counts.sum(axis=1)
    if check:
        if (counts < 0).any() or (counts > 4).any():
            raise ValueError("各牌の枚数は 0..4 でなければなりません")
        if (total > 14).any() or (total % 3 == 0).any():
            raise ValueError("合計枚数は 1,2,4,5,7,8,10,11,13,14 のいずれかでなければなりません")
    result = _regular(counts, _ablate)
    full = total >= 13
    ct = np.broadcast_to(np.asarray(use_chiitoitsu, dtype=bool), result.shape) & full
    ko = np.broadcast_to(np.asarray(use_kokushi, dtype=bool), result.shape) & full
    if ct.any():
        result = np.where(ct, np.minimum(result, _chiitoitsu(counts)), result)
    if ko.any():
        result = np.where(ko, np.minimum(result, _kokushi(counts)), result)
    return result.astype(np.int8)


def shanten(counts34, use_chiitoitsu: bool = True, use_kokushi: bool = True) -> int:
    return int(shanten_batch(np.asarray(counts34, dtype=np.int64)[None, :], use_chiitoitsu, use_kokushi)[0])


if __name__ == "__main__":
    import time

    t0 = time.time()
    tb = build_tables()
    print(f"表を構築: 行 {tb['v'].shape[0]:,}  前線の最大幅 K={tb['v'].shape[1]}  {time.time() - t0:.1f} 秒")
    widths = (tb["v"] > -64).sum(axis=1)
    print("前線の幅の分布:", {int(k): int((widths == k).sum()) for k in np.unique(widths)})
