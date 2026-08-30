"""打者の強さを条件にする案 (第二十九章 第 4 項) の **決め手になる数字** を測る。

【何が決め手か 2026-08-31】
player_coverage.py で「1 人あたり 304 席、100 席以上の打者が全席の 95.1%」と分かった。
だが **SE だけでは何も言えない**。効くかどうかを決めるのは

    信頼性 = 真の分散 / 観測された分散
           = (観測分散 - 雑音分散) / 観測分散

である。打者間で観測される放銃率のばらつきが、**本当に腕の差なのか、
それとも標本雑音なのか**。信頼性が低ければ、条件に入れているのは雑音であり、
モデルは意味の無い軸を学ぶことになる。

雑音分散は二項分布から解析的に出る: p(1-p)/n を打者ごとに平均する。
観測分散から引けば真の分散が残る (Spearman の減衰補正と同じ考え方)。

【なぜ平均順位ではなく行動統計か、そしてその落とし穴】
平均順位は 1 半荘あたりの分散が大きく (SD ≒ 1.06)、304 半荘でも SE 0.061。
凤凰卓内部の真の腕の幅がその程度なら信頼性は 0.5 を切る。
行動統計は 1 席 ≒ 8 局なので観測数が 1 桁多く、SE は小さい。

ただし **放銃率が低い = 強い、ではない**。ただ盖牌しているだけの弱者も低い。
そこでこのスクリプトは、行動統計を **平均順位の予測子** として回帰し、
「予測順位」を強さ指数として組み立てたときの信頼性まで出す。
条件に入れるべきはこの指数であって、生の風格統計ではない。
"""

from __future__ import annotations

import glob
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def scan(path: str):
    """1 牌譜 -> [(名前, 局数, 放銃, 和了, 立直, 副露, 順位)] x 4"""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            ev = [json.loads(l) for l in fh]
    except Exception:
        return []
    if not ev or ev[0].get("type") != "start_game":
        return []
    names = ev[0]["names"]
    if len(names) != 4:
        return []

    kyoku = 0
    score = np.full(4, 25000.0)
    dealin = np.zeros(4, dtype=np.int64)
    hora = np.zeros(4, dtype=np.int64)
    reach = np.zeros(4, dtype=np.int64)
    call = np.zeros(4, dtype=np.int64)
    for e in ev:
        t = e.get("type")
        if t == "start_kyoku":
            kyoku += 1
        elif t == "hora":
            hora[e["actor"]] += 1
            if e.get("target") is not None and e["target"] != e["actor"]:
                dealin[e["target"]] += 1
            score += np.asarray(e.get("deltas", [0, 0, 0, 0]), dtype=float)
        elif t == "ryukyoku":
            score += np.asarray(e.get("deltas", [0, 0, 0, 0]), dtype=float)
        elif t == "reach":
            reach[e["actor"]] += 1
        elif t in ("pon", "chi", "daiminkan", "ankan", "kakan"):
            call[e["actor"]] += 1
    if kyoku == 0:
        return []
    # 順位。同点は座順 (東家に近いほう) が上、という慣習に近似する。
    order = sorted(range(4), key=lambda i: (-score[i], i))
    rank = np.empty(4, dtype=np.int64)
    for r, i in enumerate(order):
        rank[i] = r + 1
    return [(names[i], kyoku, int(dealin[i]), int(hora[i]),
             int(reach[i]), int(call[i]), int(rank[i])) for i in range(4)]


def reliability(rate: np.ndarray, n: np.ndarray, w: np.ndarray) -> tuple:
    """観測分散から二項雑音を引いて、真の分散と信頼性を返す。"""
    mean = float(np.average(rate, weights=w))
    obs = float(np.average((rate - mean) ** 2, weights=w))
    noise = float(np.average(mean * (1 - mean) / n, weights=w))
    true = max(obs - noise, 0.0)
    return mean, np.sqrt(obs), np.sqrt(true), np.sqrt(noise), (true / obs if obs > 0 else 0.0)


def main() -> None:
    files = sorted(glob.glob("data/logs/**/*.mjson", recursive=True))
    print(f"牌譜 {len(files):,} 個を走査する")
    acc = defaultdict(lambda: np.zeros(7))     # 席, 局, 放銃, 和了, 立直, 副露, 順位和
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, rows in enumerate(ex.map(scan, files, chunksize=128)):
            for name, kyoku, di, ho, re, ca, rk in rows:
                a = acc[name]
                a[0] += 1; a[1] += kyoku; a[2] += di
                a[3] += ho; a[4] += re; a[5] += ca; a[6] += rk
            if i % 20000 == 0 and i:
                print(f"  {i:,}/{len(files):,}", flush=True)

    names = list(acc)
    A = np.array([acc[k] for k in names])
    seats, kyoku, di, ho, re, ca, rksum = A.T
    print(f"\n打者 {len(names):,} 人 / 延べ {seats.sum():,.0f} 席 / {kyoku.sum():,.0f} 局")

    for min_seat in (100, 200, 400):
        m = seats >= min_seat
        print()
        print("=" * 78)
        print(f"【席数 {min_seat} 以上の打者 {m.sum():,} 人 "
              f"(全席の {seats[m].sum()/seats.sum():.1%})】")
        print("=" * 78)
        print(f"  {'統計量':10s} {'平均':>8s} {'観測SD':>8s} {'真のSD':>8s} "
              f"{'雑音SD':>8s} {'信頼性':>8s}")
        for label, num, den in (("放銃率", di[m], kyoku[m]), ("和了率", ho[m], kyoku[m]),
                                ("立直率", re[m], kyoku[m]), ("副露率", ca[m], kyoku[m])):
            mu, o, t, nz, rel = reliability(num / den, den, seats[m])
            print(f"  {label:10s} {mu:8.4f} {o:8.4f} {t:8.4f} {nz:8.4f} {rel:8.1%}")
        # 平均順位は二項ではないので、1 半荘の分散 (順位の分散 = 1.25) から雑音を出す
        rank = rksum[m] / seats[m]
        mu = float(np.average(rank, weights=seats[m]))
        obs = float(np.average((rank - mu) ** 2, weights=seats[m]))
        noise = float(np.average(1.25 / seats[m], weights=seats[m]))
        true = max(obs - noise, 0.0)
        print(f"  {'平均順位':10s} {mu:8.4f} {np.sqrt(obs):8.4f} {np.sqrt(true):8.4f} "
              f"{np.sqrt(noise):8.4f} {true/obs if obs>0 else 0:8.1%}")

        # 行動統計から平均順位を予測する。これが「強さ指数」の中身。
        X = np.column_stack([di[m] / kyoku[m], ho[m] / kyoku[m],
                             re[m] / kyoku[m], ca[m] / kyoku[m], np.ones(int(m.sum()))])
        w = seats[m]
        Xw = X * np.sqrt(w)[:, None]
        beta, *_ = np.linalg.lstsq(Xw, rank * np.sqrt(w), rcond=None)
        pred = X @ beta
        r = float(np.corrcoef(pred, rank)[0, 1])
        print()
        print(f"  行動統計 -> 平均順位 の回帰: 相関 {r:.3f} (観測順位との)")
        print(f"    係数 放銃 {beta[0]:+.3f} / 和了 {beta[1]:+.3f} / "
              f"立直 {beta[2]:+.3f} / 副露 {beta[3]:+.3f}")
        # 観測順位には雑音が乗っているので、真の順位との相関は減衰補正で上がる
        rel_rank = true / obs if obs > 0 else 0.0
        if rel_rank > 0:
            print(f"    真の腕との相関 (減衰補正後): {min(r / np.sqrt(rel_rank), 1.0):.3f}")
        print(f"    予測順位の SD {pred.std():.4f}  "
              f"(真の順位の SD {np.sqrt(true):.4f} のうちこれだけ説明できる)")


if __name__ == "__main__":
    main()
