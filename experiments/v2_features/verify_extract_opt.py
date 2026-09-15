"""
抽出器の高速化の前後で出力が全要素一致することを実牌譜の局面で確かめ、速さを比べる。

  python experiments/v2_features/verify_extract_opt.py --old PATH_TO_OLD_feature_extractor_v2.py --files 30

終了コード: 0 = 全局面で state_u8 / cond_vec / seq_hist が完全一致 / 1 = 不一致あり
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import feature_extractor_v2 as NEW  # noqa: E402
from mjai_parser import MjaiReplayParser  # noqa: E402

LOG_DIR = os.path.join(ROOT, "data", "logs", "2024_mjai", "2024")


class Collect(MjaiReplayParser):
    def __init__(self):
        super().__init__(NEW.FeatureExtractorV2(), label_version=2, rng=np.random.default_rng(0))
        self.states = []

    def _emit(self, seat, action, legal_mask, decision_type, last_tile=None, last_actor=None,
              drawn_tile=None, hand_override=None):
        before = len(self.kyoku_samples)
        super()._emit(seat, action, legal_mask, decision_type, last_tile, last_actor, drawn_tile, hand_override)
        if len(self.kyoku_samples) > before:
            self.states.append(self._game_state(seat, decision_type, last_tile, last_actor, drawn_tile, hand_override))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--files", type=int, default=30)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("fe_v2_old", args.old)
    OLD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(OLD)

    files = sorted(os.listdir(LOG_DIR))
    pick = np.random.default_rng(777).choice(len(files), size=args.files, replace=False)
    c = Collect()
    for i in pick:
        c.parse_file(os.path.join(LOG_DIR, files[i]))
    states = c.states
    old_ext, new_ext = OLD.FeatureExtractorV2(), NEW.FeatureExtractorV2()

    bad = 0
    t_old = t_new = 0.0
    for gs in states:
        t0 = time.perf_counter()
        a = old_ext.extract(gs)
        t1 = time.perf_counter()
        b = new_ext.extract(gs)
        t2 = time.perf_counter()
        t_old += t1 - t0
        t_new += t2 - t1
        same = (np.array_equal(a["state_u8"], b["state_u8"]) and np.array_equal(a["cond_vec"], b["cond_vec"])
                and np.array_equal(a["seq_hist"], b["seq_hist"]))
        if not same:
            bad += 1
            if bad <= 3:
                diff_ch = np.nonzero((a["state_u8"] != b["state_u8"]).any(axis=1))[0].tolist()
                diff_cv = np.nonzero(a["cond_vec"] != b["cond_vec"])[0].tolist()
                print("不一致: 通道", diff_ch, "条件", diff_cv, "手", len(gs.closed_hand))
    n = len(states)
    print(f"局面 {n:,}  不一致 {bad}  旧 {t_old / n * 1e3:.3f} ms  新 {t_new / n * 1e3:.3f} ms")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
