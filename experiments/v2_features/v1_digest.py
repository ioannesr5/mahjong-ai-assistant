"""
v1 の経路 (MjaiReplayParser 既定 + MahjongFeatureExtractor256) のサンプルを牌譜ごとに摘要にする。

  python v1_digest.py --impl DIR --out digests.json [--files 60]

--impl に mjai_parser.py と feature_extractor.py の置き場所を渡す (HEAD の写し / 現在の作業木)。
二つの摘要が全牌譜で一致すれば、v2 用に足した追跡が v1 の出力を 1 ビットも変えていない証拠になる。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", type=int, default=60)
    args = ap.parse_args()
    # 実装の置き場所を最優先、残り (actions / dealin_value など) はリポジトリから
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.abspath(args.impl))
    import numpy as np

    import feature_extractor
    import mjai_parser

    for mod in (feature_extractor, mjai_parser):
        assert os.path.dirname(os.path.abspath(mod.__file__)) == os.path.abspath(args.impl), mod.__file__

    from data_builder import samples_to_arrays

    log_dir = os.path.join(ROOT, "data", "logs", "2024_mjai", "2024")
    files = sorted(os.listdir(log_dir))
    pick = sorted(np.random.default_rng(99).choice(len(files), size=args.files, replace=False).tolist())
    parser = mjai_parser.MjaiReplayParser(feature_extractor.MahjongFeatureExtractor256(),
                                          rng=np.random.default_rng(0))
    out = {}
    for i in pick:
        samples = parser.parse_file(os.path.join(log_dir, files[i]))
        arrays = samples_to_arrays(samples, game_id=i)
        h = hashlib.sha256()
        for name in sorted(arrays):
            a = np.ascontiguousarray(arrays[name])
            h.update(name.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        out[files[i]] = [len(samples), h.hexdigest()]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"{len(out)} 局, サンプル {sum(v[0] for v in out.values()):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
