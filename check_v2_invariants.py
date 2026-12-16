"""
実牌譜で特徴量 v2 の不変量を確かめる (牌譜には全員の手牌があるので、真の値と突き合わせられる)。

  python check_v2_invariants.py --files 2000 --workers 24

確かめること:
  1. ロン: 和了牌が打たれた時点で、和了者の不可荣和集合 S (現物・立直後通過・同巡通過) に入っていない
  2. ロン: 和了者の手 (13 枚) の待ち通道に和了牌が立っている。振聴の印は 0
  3. ツモ: 14 枚の手の向聴数 (一般形/七対子/国士の最小) が -1
  4. 未見枚数 >= 他の 3 人の手に実際にある枚数 (可視枚数の二重計上を検出する)
  5. 抽出が例外を出さない (事件列と捨て牌の不整合、可視 > 4 など)

終了コード: 0 = 違反なし (ロン・ツモを 1 件以上確かめた) / 1 = 違反あり / 2 = 何も確かめられなかった
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

import actions as A
import feature_extractor_v2 as F
from feature_extractor import parse_tile
from mjai_parser import MjaiReplayParser, tiles_to_counts

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "logs", "2024_mjai", "2024")


class CheckingParser(MjaiReplayParser):
    def __init__(self):
        super().__init__(F.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
        self.stats: Counter = Counter()
        self.violations: list[str] = []
        self._game_total: int | None = None

    def _reset_kyoku(self, event: dict) -> None:
        super()._reset_kyoku(event)
        if self._game_total is None:
            self._game_total = sum(p.score for p in self.players) + self.kyotaku * 1000

    def _settle_multi(self, deltas: list[int], winners: set[int] | None = None,
                      losers: set[int] | None = None):
        out = super()._settle_multi(deltas, winners=winners, losers=losers)
        if self._game_total is not None:
            rem_kyotaku = 0 if winners else self.kyotaku * 1000
            total = sum(p.score for p in self.players) + rem_kyotaku
            if total != self._game_total:
                self.violations.append(f"局終了時の合計点不一致: {total} != {self._game_total}")
        return out

    def _emit(self, seat, action, legal_mask, decision_type, last_tile=None, last_actor=None,
              drawn_tile=None, hand_override=None):
        before = len(self.kyoku_samples)
        super()._emit(seat, action, legal_mask, decision_type, last_tile, last_actor, drawn_tile, hand_override)
        if len(self.kyoku_samples) == before:
            return
        sample = self.kyoku_samples[-1]
        gs = self._game_state(seat, decision_type, last_tile, last_actor, drawn_tile, hand_override)
        out = self.extractor.extract(gs)
        T, cv = out["state_u8"], out["cond_vec"]
        self.stats["samples"] += 1

        if legal_mask[A.ANKAN] > 0.5:
            self.stats["ankan_legal"] += 1
            if action == A.ANKAN:
                self.stats["ankan_taken"] += 1
        if legal_mask[A.KAKAN] > 0.5:
            self.stats["kakan_legal"] += 1
            if action == A.KAKAN:
                self.stats["kakan_taken"] += 1

        if len(gs.closed_hand) % 3 == 1 and round(float(cv[59]) * 8) == 0:
            if T[F.CH_EFF_PON].any() or T[F.CH_EFF_CHI].any():
                self.violations.append("3n+1 聴牌(shanten=0)なのに CH_EFF_PON/CH_EFF_CHI が立っている")

        gen, rpass, sturn = F.pass_sets(gs)
        S_all = gen | rpass | sturn
        dng = sample.danger.reshape(3, 34)
        dl = sample.dealin_pt.reshape(3, 34)
        for rel in (1, 2, 3):
            opp = (seat + rel) % 4
            if (dng[rel - 1][S_all[opp]] > 0).any() or (dl[rel - 1][S_all[opp]] > 0).any():
                self.violations.append(f"他家 {opp} の S (振聴/現物) 牌に danger>0 または dealin_pt>0 がある")

        unseen = T[F.CH_UNSEEN : F.CH_UNSEEN + 4].sum(axis=0).astype(int)
        others = np.zeros(34, dtype=int)
        for s in range(4):
            if s != seat:
                others += tiles_to_counts(self.players[s].hand)
        if (unseen < others).any():
            t = int(np.nonzero(unseen < others)[0][0])
            self.violations.append(f"未見 {unseen[t]} < 他家の手 {others[t]} (牌 {t})")

        if action == A.RON and last_tile is not None:
            self.stats["ron"] += 1
            t = parse_tile(last_tile)[0]
            if gen[seat, t] or rpass[seat, t] or sturn[seat, t]:
                kind = "現物" if gen[seat, t] else ("立直後通過" if rpass[seat, t] else "同巡通過")
                self.violations.append(f"ロン牌 {last_tile} が和了者の S ({kind}) に入っている")
            if T[F.CH_EFF_WAIT, t] != 1:
                self.violations.append(f"ロン牌 {last_tile} が和了者の待ち通道に無い (手 {len(gs.closed_hand)} 枚)")
            if cv[64] != 0.0:
                self.violations.append(f"ロンしたのに振聴の印 (牌 {last_tile})")
        if action == A.TSUMO:
            self.stats["tsumo"] += 1
            reg = round(float(cv[59]) * 8)
            ct = round(float(cv[60]) * 6) if len(gs.closed_hand) >= 13 else 99
            ko = round(float(cv[61]) * 13) if len(gs.closed_hand) >= 13 else 99
            if min(reg, ct, ko) != -1:
                self.violations.append(f"ツモ和了の手の向聴数が -1 でない ({reg}, {ct}, {ko})")


def _work(path):
    p = CheckingParser()
    try:
        p.parse_file(path)
        err = None
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
    return os.path.basename(path), dict(p.stats), p.violations, err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()
    files = sorted(os.listdir(LOG_DIR))
    pick = np.random.default_rng(args.seed).choice(len(files), size=args.files, replace=False)
    paths = [os.path.join(LOG_DIR, files[i]) for i in pick]
    total: Counter = Counter()
    violations, errors = [], Counter()
    t0 = time.time()
    with Pool(args.workers) as pool:
        for name, stats, viol, err in pool.imap_unordered(_work, paths, chunksize=4):
            total.update(stats)
            violations += [f"{name}: {v}" for v in viol]
            if err:
                errors[err.split(":")[0]] += 1
                if sum(errors.values()) <= 5:
                    print("例外:", name, err)
    print(f"{args.files} 局 {time.time() - t0:.0f} 秒  {dict(total)}  例外 {dict(errors)}")
    if total["ankan_legal"] > 0:
        print(f"  P(ANKAN|legal) = {total['ankan_taken'] / total['ankan_legal']:.3f} ({total['ankan_taken']}/{total['ankan_legal']})")
    if total["kakan_legal"] > 0:
        print(f"  P(KAKAN|legal) = {total['kakan_taken'] / total['kakan_legal']:.3f} ({total['kakan_taken']}/{total['kakan_legal']})")
    print(f"違反 {len(violations)} 件")
    for v in violations[:20]:
        print("  ", v)
    if violations or errors:
        return 1
    if total["ron"] == 0 or total["tsumo"] == 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
