"""対応のある順位差の計算。第二十五・二十六段の判定台本が共用する。

paired_rank_test.py は人が読む報告を出す道具で、判定台本から数を
取り出すには向かないので、計算だけをここに切り出した。
中身の式は paired_rank_test.py と同じ (差の標本 SD / sqrt(n))。
"""

from __future__ import annotations

import csv
import math

Z99 = 2.5758293


def load_ranks(files, keep=None):
    """カンマ区切り文字列またはリストの CSV から {種: 順位}。

    keep を渡すと、その種だけを残す。**残したあとの集合が keep と
    完全に一致しなければ落とす** (黙って部分集合で比べない)。
    """
    if isinstance(files, str):
        files = [f for f in files.split(",") if f]
    d = {}
    for p in files:
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                s = int(r["seed"])
                if keep is not None and s not in keep:
                    continue
                if s in d:
                    raise SystemExit(f"★ 種 {s} が重複 ({p})")
                d[s] = int(r["rank"])
    if keep is not None and set(d) != set(keep):
        raise SystemExit(f"★ 絞り込み後の種 {len(d)} 個が要求 {len(keep)} 個と一致しない")
    return d


def read_list(marker):
    """arm_runner.py の印 ({stem}.list) から断片の一覧を読む。無ければ落とす。"""
    try:
        with open(marker, encoding="utf-8") as fh:
            return [f for f in fh.read().strip().split(",") if f]
    except OSError:
        raise SystemExit(f"★ 印 {marker} が無い。その腕は完了していない")


def seed_set(base, n_slot_ids, idx_start, idx_count):
    return {base + s * 1_000_000 + i
            for s in range(n_slot_ids)
            for i in range(idx_start, idx_start + idx_count)}


def paired(a, b):
    """b - a の平均順位差。(n, 差, SD(差), SE)。種の集合が違えば落とす。"""
    if set(a) != set(b):
        raise SystemExit(f"★ 種の集合が違う ({len(a)} 対 {len(b)})")
    ks = sorted(a)
    d = [b[k] - a[k] for k in ks]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    if sd == 0.0:
        # 貪欲手番・牌山固定で二腕が全行同じなら、旗が効いていないか
        # 同じ断片を二度渡している。z を割り算で出す前にここで止める。
        raise SystemExit("★ 二腕の順位が全行同一。旗が効いていないか、同じ断片を渡している")
    return n, m, sd, sd / math.sqrt(n)


def mean(d):
    return sum(d.values()) / len(d)


def pool(estimates):
    """[(差, SE), ...] の逆分散加重。(差, SE)。"""
    w = [1.0 / se ** 2 for _, se in estimates]
    m = sum(x * wi for (x, _), wi in zip(estimates, w)) / sum(w)
    return m, math.sqrt(1.0 / sum(w))


def ci99(m, se):
    return m - Z99 * se, m + Z99 * se
