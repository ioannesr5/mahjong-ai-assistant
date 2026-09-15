"""
hand_efficiency をライブラリ (mahjong 2.0.0) による愚直な計算と突き合わせ、速度を測る。

  python test_hand_efficiency.py              既定 4,000 局面 (打牌前 2,000 + 待ち 2,000)
終了コード: 0 = 全一致 / 1 = 不一致あり / 2 = 試験が自明 (受け入れや待ちが一度も出ない)
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from mahjong.shanten import Shanten

from hand_efficiency import NOT_HELD, discard_efficiency, draw_efficiency

CALC = Shanten()


def lib(counts, menzen):
    return CALC.calculate_shanten(list(map(int, counts)), use_chiitoitsu=menzen, use_kokushi=menzen)


def random_state(rng, n_closed):
    """門前 n_closed 枚 + 副露 (4 - n_closed//3) 組ぶんの自分の牌 + 他の見えている牌 を作る。"""
    wall = rng.permutation(np.repeat(np.arange(34), 4))
    n_melds = (14 - n_closed) // 3
    closed = np.bincount(wall[:n_closed], minlength=34)
    own_meld = np.bincount(wall[n_closed : n_closed + 3 * n_melds], minlength=34)
    other = np.bincount(wall[40 : 40 + int(rng.integers(0, 60))], minlength=34)
    unseen = 4 - closed - own_meld - other
    return closed, own_meld, unseen, n_melds == 0


def brute_discard(closed, unseen, menzen):
    base = lib(closed, menzen)
    after = np.full(34, NOT_HELD)
    ukeire = np.zeros(34, dtype=np.int64)
    for t in range(34):
        if closed[t] == 0:
            continue
        h = closed.copy()
        h[t] -= 1
        s = lib(h, menzen)
        after[t] = s
        for u in range(34):
            if h[u] >= 4:
                continue
            h[u] += 1
            if lib(h, menzen) < s:
                ukeire[t] += unseen[u]
            h[u] -= 1
    return base, after, ukeire


def brute_draw(closed, own_all, unseen, menzen):
    base = lib(closed, menzen)
    accept = np.zeros(34, dtype=bool)
    for u in range(34):
        if closed[u] >= 4 or own_all[u] >= 4:
            continue
        h = closed.copy()
        h[u] += 1
        accept[u] = lib(h, menzen) < base
    return base, accept, int((accept * unseen).sum())


def fixed_examples() -> int:
    """手で確かめられる例。1m2m3m 4p5p6p 7s8s9s 東東東 5m は 5m 単騎。"""
    bad = 0
    names = [f"{n}m" for n in range(1, 10)] + [f"{n}p" for n in range(1, 10)] + [f"{n}s" for n in range(1, 10)] + list("ESWNPFC")
    idx = {n: i for i, n in enumerate(names)}
    h13 = np.zeros(34, dtype=np.int64)
    for t in ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "E", "5m"]:
        h13[idx[t]] += 1
    unseen = np.full(34, 3)
    unseen[idx["5m"]] = 2
    unseen[idx["9p"]] = 1
    r = draw_efficiency(h13[None], unseen[None], np.array([True]))
    ok = int(r["shanten"][0]) == 0 and np.nonzero(r["accept"][0])[0].tolist() == [idx["5m"]] and int(r["count"][0]) == 2
    print("例1 (5m 単騎):", "一致" if ok else f"不一致 {r}")
    bad += not ok
    h14 = h13.copy()
    h14[idx["9p"]] += 1
    r = discard_efficiency(h14[None], unseen[None], np.array([True]))
    ok = (int(r["after"][0, idx["9p"]]) == 0 and int(r["ukeire"][0, idx["9p"]]) == 2
          and int(r["after"][0, idx["5m"]]) == 0 and int(r["ukeire"][0, idx["5m"]]) == 1
          and int(r["after"][0, idx["2m"]]) == 1 and int(r["after"][0, idx["1p"]]) == NOT_HELD)
    print("例2 (9p を足した 14 枚):", "一致" if ok else f"不一致 after={r['after'][0]} ukeire={r['ukeire'][0]}")
    bad += not ok
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    bad = fixed_examples()

    nontrivial = {"ukeire>0": 0, "after differs": 0, "tenpai waits": 0, "melded": 0}
    t_fast = t_lib = 0.0
    for kind in ("discard", "draw"):
        for _ in range(args.n):
            n_closed = int(rng.choice([14, 11, 8, 5, 2])) if kind == "discard" else int(rng.choice([13, 10, 7, 4, 1]))
            closed, own_meld, unseen, menzen = random_state(rng, n_closed)
            nontrivial["melded"] += not menzen
            if kind == "discard":
                t0 = time.perf_counter()
                r = discard_efficiency(closed[None], unseen[None], np.array([menzen]))
                t_fast += time.perf_counter() - t0
                t0 = time.perf_counter()
                base, after, ukeire = brute_discard(closed, unseen, menzen)
                t_lib += time.perf_counter() - t0
                same = (int(r["shanten"][0]) == base and (r["after"][0] == after).all() and (r["ukeire"][0] == ukeire).all())
                nontrivial["ukeire>0"] += int((ukeire > 0).any())
                held = after[after != NOT_HELD]
                nontrivial["after differs"] += int(len(set(held.tolist())) > 1)
            else:
                own_all = closed + own_meld
                t0 = time.perf_counter()
                r = draw_efficiency(closed[None], unseen[None], np.array([menzen]), own_all[None])
                t_fast += time.perf_counter() - t0
                t0 = time.perf_counter()
                base, accept, count = brute_draw(closed, own_all, unseen, menzen)
                t_lib += time.perf_counter() - t0
                same = (int(r["shanten"][0]) == base and (r["accept"][0] == accept).all() and int(r["count"][0]) == count)
                nontrivial["tenpai waits"] += int(base == 0 and accept.any())
            if not same:
                bad += 1
                if bad <= 5:
                    print("不一致:", kind, closed.tolist(), "menzen", menzen)
    print("非自明な局面の数:", nontrivial)
    print(f"1 局面あたり: 高速版 {t_fast / (2 * args.n) * 1e3:.3f} ms, ライブラリ愚直 {t_lib / (2 * args.n) * 1e3:.2f} ms")

    # 32 卓ぶんをまとめた時の速度 (評価で使う形)
    states = [random_state(rng, 14) for _ in range(32)]
    C = np.stack([s[0] for s in states])
    U = np.stack([s[2] for s in states])
    M = np.ones(32, dtype=bool)
    discard_efficiency(C, U, M)
    t0 = time.perf_counter()
    for _ in range(50):
        discard_efficiency(C, U, M)
    print(f"32 局面まとめて (14 枚・打牌前): {(time.perf_counter() - t0) / 50 * 1e3:.2f} ms / 回")

    if bad:
        print(f"結果: 不一致 {bad} 件")
        return 1
    if min(nontrivial.values()) == 0:
        print("結果: 全一致だが試験が自明")
        return 2
    print("結果: 全一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
