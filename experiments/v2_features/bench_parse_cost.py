"""
牌譜 1 局あたり・1 サンプルあたりの解析耗時を、抽出器・オラクルラベル・残りに分けて測る。

  python experiments/v2_features/bench_parse_cost.py --files 40 [--v2]

--v2 を付けると feature_extractor_v2 を使う (実装後)。比較は同じ 40 局で行う。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import mjai_parser as MP  # noqa: E402

LOG_DIR = os.path.join(ROOT, "data", "logs", "2024_mjai", "2024")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=40)
    ap.add_argument("--v2", action="store_true")
    args = ap.parse_args()

    if args.v2:
        from feature_extractor_v2 import FeatureExtractorV2 as Ext
    else:
        from feature_extractor import MahjongFeatureExtractor256 as Ext
    ext = Ext()
    # v2 はラベル修正 (門前だけの待ち計算) も込みで測る。v5 を建てるときの実際の経路と同じにするため
    parser = MP.MjaiReplayParser(ext, label_version=2 if args.v2 else 1)

    t_ext = [0.0]
    t_lab = [0.0]
    orig_extract = ext.extract
    orig_labels = parser._oracle_labels

    def timed_extract(gs):
        t0 = time.perf_counter()
        out = orig_extract(gs)
        t_ext[0] += time.perf_counter() - t0
        return out

    def timed_labels(actor):
        t0 = time.perf_counter()
        out = orig_labels(actor)
        t_lab[0] += time.perf_counter() - t0
        return out

    ext.extract = timed_extract
    parser._oracle_labels = timed_labels

    files = sorted(os.listdir(LOG_DIR))
    pick = np.random.default_rng(123).choice(len(files), size=args.files, replace=False)
    n = 0
    t0 = time.perf_counter()
    for i in pick:
        n += len(parser.parse_file(os.path.join(LOG_DIR, files[i])))
    total = time.perf_counter() - t0
    print(f"{'v2' if args.v2 else 'v1'}: {args.files} 局 {n:,} サンプル  合計 {total:.1f} 秒")
    print(f"  1 サンプルあたり 合計 {total / n * 1e3:.3f} ms  抽出 {t_ext[0] / n * 1e3:.3f} ms  "
          f"ラベル {t_lab[0] / n * 1e3:.3f} ms  残り {(total - t_ext[0] - t_lab[0]) / n * 1e3:.3f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
