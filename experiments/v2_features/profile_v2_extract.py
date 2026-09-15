"""
特徴量 v2 の抽出のどこに時間が掛かっているかを測る。

  python experiments/v2_features/profile_v2_extract.py --files 8

牌譜を解析して MahjongGameState を集め、抽出だけを cProfile で繰り返す (解析やラベルの時間を混ぜない)。
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import feature_extractor_v2 as F  # noqa: E402
from mjai_parser import MjaiReplayParser  # noqa: E402

LOG_DIR = os.path.join(ROOT, "data", "logs", "2024_mjai", "2024")


class Collect(MjaiReplayParser):
    def __init__(self):
        super().__init__(F.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
        self.states = []

    def _emit(self, seat, action, legal_mask, decision_type, last_tile=None, last_actor=None,
              drawn_tile=None, hand_override=None):
        before = len(self.kyoku_samples)
        super()._emit(seat, action, legal_mask, decision_type, last_tile, last_actor, drawn_tile, hand_override)
        if len(self.kyoku_samples) > before:
            self.states.append(self._game_state(seat, decision_type, last_tile, last_actor, drawn_tile, hand_override))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=8)
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    files = sorted(os.listdir(LOG_DIR))
    pick = np.random.default_rng(123).choice(len(files), size=args.files, replace=False)
    c = Collect()
    for i in pick:
        c.parse_file(os.path.join(LOG_DIR, files[i]))
    states = c.states
    ext = F.FeatureExtractorV2()
    for gs in states[:50]:
        ext.extract(gs)

    t0 = time.perf_counter()
    for gs in states:
        ext.extract(gs)
    dt = (time.perf_counter() - t0) / len(states)
    n_discard = sum(1 for gs in states if len(gs.closed_hand) % 3 == 2)
    print(f"局面 {len(states):,} (3n+2 枚 {n_discard:,})  抽出 {dt * 1e3:.3f} ms / 局面")

    pr = cProfile.Profile()
    pr.enable()
    for gs in states:
        ext.extract(gs)
    pr.disable()
    st = pstats.Stats(pr)
    st.sort_stats("tottime").print_stats(args.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
