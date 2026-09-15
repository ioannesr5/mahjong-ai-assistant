"""
shanten_fast をライブラリ (mahjong 2.0.0 の Shanten) と突き合わせる。1 件の不一致も許さない。

  python test_shanten_fast.py            既定: 網羅 (萬子 1 色の全手) + 無作為 300 万手
  python test_shanten_fast.py --n 300000 無作為の手数を変える

手の作り方は 4 種類 (いずれも各牌 4 枚以内、合計は 3 の倍数でない 1..14 枚):
  exhaustive  1 色 9 種の枚数の全組合せ (405,350 通りのうち合計が有効なもの) を萬子・筒子・索子に置く
  wall        136 枚の山から無作為に引く (実戦に近い)
  dense       少数の牌種に集中させる (3 枚・4 枚持ち、四枚持ちの補正、字牌四枚が頻出する)
  honors      字牌を多めに混ぜる

加えて「試験が本当に落ちる」ことを確かめる: 四枚持ちの補正 (Q) と字牌四枚の下限 (J) を
それぞれ外した版では不一致が出なければならない (その経路を試験が通っている証拠)。

終了コード: 0 = 全一致かつ両方の経路で検出力あり / 1 = 不一致あり / 2 = 検出力なし (試験自体が不十分)
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from multiprocessing import Pool

import numpy as np

VALID_TOTALS = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14)


def _gen_wall(rng, n):
    out = np.zeros((n, 34), dtype=np.int64)
    sizes = rng.choice(VALID_TOTALS, size=n)
    wall = np.repeat(np.arange(34), 4)
    for r in range(n):
        tiles = rng.choice(wall, size=sizes[r], replace=False)
        np.add.at(out[r], tiles, 1)
    return out


def _gen_dense(rng, n, honor_bias=False):
    out = np.zeros((n, 34), dtype=np.int64)
    sizes = rng.choice(VALID_TOTALS, size=n)
    for r in range(n):
        k = int(rng.integers(2, 8))
        if honor_bias:
            kinds = np.concatenate([rng.choice(np.arange(27, 34), size=min(k, 4), replace=False),
                                    rng.choice(27, size=k, replace=False)])
        else:
            base = int(rng.integers(0, 27))
            kinds = np.unique(np.concatenate([
                np.clip(base + rng.integers(-3, 4, size=k), 0, 33), rng.choice(34, size=2)]))
        pool = np.repeat(kinds, 4)
        take = min(int(sizes[r]), len(pool))
        while take % 3 == 0:
            take -= 1
        tiles = rng.choice(pool, size=take, replace=False)
        np.add.at(out[r], tiles, 1)
    return out


def _library_worker(args):
    counts, ct, ko = args
    from mahjong.shanten import Shanten

    calc = Shanten()
    return np.array(
        [calc.calculate_shanten(c.tolist(), use_chiitoitsu=bool(a), use_kokushi=bool(b))
         for c, a, b in zip(counts, ct, ko)],
        dtype=np.int8,
    )


def _library(pool, counts, ct, ko, workers):
    chunks = np.array_split(np.arange(len(counts)), workers * 8)
    parts = pool.map(_library_worker, [(counts[i], ct[i], ko[i]) for i in chunks if len(i)])
    return np.concatenate(parts)


def _exhaustive_suit_hands():
    rows = []
    for combo in itertools.product(range(5), repeat=9):
        s = sum(combo)
        if s in VALID_TOTALS:
            rows.append(combo)
    base = np.array(rows, dtype=np.int64)
    out = np.zeros((len(base) * 3, 34), dtype=np.int64)
    for s in range(3):
        out[s * len(base) : (s + 1) * len(base), 9 * s : 9 * s + 9] = base
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3_000_000, help="無作為の手数 (wall/dense/honors に配分)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20260916)
    args = ap.parse_args()

    import shanten_fast as sf

    rng = np.random.default_rng(args.seed)
    sets = {"exhaustive": _exhaustive_suit_hands()}
    n3 = args.n // 3
    t0 = time.time()
    sets["wall"] = _gen_wall(rng, n3)
    sets["dense"] = _gen_dense(rng, n3)
    sets["honors"] = _gen_dense(rng, args.n - 2 * n3, honor_bias=True)
    print(f"手の生成 {time.time() - t0:.0f} 秒: " + ", ".join(f"{k} {len(v):,}" for k, v in sets.items()), flush=True)

    bad = 0
    detect = {"Q": 0, "J": 0}
    with Pool(args.workers) as pool:
        for name, counts in sets.items():
            assert (counts <= 4).all() and np.isin(counts.sum(axis=1), VALID_TOTALS).all(), name
            ct = rng.random(len(counts)) < 0.5
            ko = rng.random(len(counts)) < 0.5
            t0 = time.time()
            ref = _library(pool, counts, ct, ko, args.workers)
            t_lib = time.time() - t0
            t0 = time.time()
            got = np.concatenate([
                sf.shanten_batch(counts[i : i + 200_000], ct[i : i + 200_000], ko[i : i + 200_000])
                for i in range(0, len(counts), 200_000)
            ])
            t_fast = time.time() - t0
            mism = np.nonzero(got != ref)[0]
            bad += len(mism)
            for ab in ("Q", "J"):
                alt = np.concatenate([
                    sf.shanten_batch(counts[i : i + 200_000], ct[i : i + 200_000], ko[i : i + 200_000], _ablate=ab)
                    for i in range(0, len(counts), 200_000)
                ])
                detect[ab] += int((alt != ref).sum())
            hist = {int(k): int((ref == k).sum()) for k in np.unique(ref)}
            print(f"[{name}] {len(counts):,} 手  不一致 {len(mism)}  ライブラリ {t_lib:.0f} 秒 (並列)  "
                  f"高速版 {t_fast:.1f} 秒  向聴分布 {hist}", flush=True)
            for i in mism[:10]:
                print("   不一致:", counts[i].tolist(), "chiitoi", bool(ct[i]), "kokushi", bool(ko[i]),
                      "ライブラリ", int(ref[i]), "高速版", int(got[i]))

    print(f"検出力: 四枚持ち補正を外すと不一致 {detect['Q']:,} 件、字牌四枚の下限を外すと {detect['J']:,} 件")
    if bad:
        print(f"結果: 不一致 {bad} 件 → 失敗")
        return 1
    if detect["Q"] == 0 or detect["J"] == 0:
        print("結果: 全一致だが、補正経路のどちらかを試験が通っていない → 試験不十分")
        return 2
    print("結果: 全一致、両経路とも検出力あり")
    return 0


if __name__ == "__main__":
    sys.exit(main())
