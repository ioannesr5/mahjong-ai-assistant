"""
特徴量 v2 の試走データ (data_v2p) が data_v4 と **行ごとに同じ局面** を持つかを全行で確かめる。

  python verify_v2p_alignment.py [--a data_v4] [--b data_v2p]

一致を要求する列 (特徴量にもラベル修正にも依らないもの):
  game_id kyoku_id step_id actor target_action decision_type legal_mask
  target_score target_score_final target_kyoku_outcome
(actor_skill は学習に使わない列なので描述だけ。下の DESCRIBE を参照)
ラベル修正で変わりうる列 (target_waits / target_tenpai / target_danger / target_dealin_pt) は
食い違った行の割合を **描述として** 出すだけ (特征v2规格.md 第四節の修正が効いている証拠)。

終了コード: 0 = 全 split の全行で一致 / 1 = 食い違いあり / 2 = 読めない
"""

from __future__ import annotations

import argparse
import os
import sys

import h5py
import numpy as np

SPLITS = ("train", "val", "test")
SAME = ("game_id", "kyoku_id", "step_id", "actor", "target_action", "decision_type", "legal_mask",
        "target_score", "target_score_final", "target_kyoku_outcome")
# 【2026-09-17 修正】actor_skill は data_v4 では --skill-index 付きで書かれたが、data_v2p の構築では
# 渡し忘れて全 0 になった。学習器はこの列を一切読まない (§43「書くだけで学習には使わない」、
# supervised_trainer.py に参照が無い) ので、閂からは外し、食い違いの割合を描述として出す
DESCRIBE = ("actor_skill",)
LABELS = ("target_waits", "target_tenpai", "target_danger", "target_dealin_pt")
STEP = 1 << 21


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="data_v4")
    ap.add_argument("--b", default="data_v2p")
    cli = ap.parse_args()
    bad = 0
    for sp in SPLITS:
        pa, pb = (os.path.join(d, f"{sp}_dataset.h5") for d in (cli.a, cli.b))
        try:
            fa, fb = h5py.File(pa, "r"), h5py.File(pb, "r")
        except OSError as exc:
            print(f"★ 開けない: {exc}")
            return 2
        with fa, fb:
            n = fa["target_action"].shape[0]
            if fb["target_action"].shape[0] != n:
                print(f"★ {sp}: 行数 {n:,} と {fb['target_action'].shape[0]:,} が違う")
                bad += 1
                continue
            if int(fb.attrs["schema_version"]) not in (6, 7):
                print(f"★ {sp}: {pb} の schema_version が 6/7 でない")
                bad += 1
            diff_label = {k: 0 for k in LABELS + DESCRIBE}
            bad_cols = {}
            for o in range(0, n, STEP):
                e = min(n, o + STEP)
                for k in SAME:
                    a, b = fa[k][o:e], fb[k][o:e]
                    if not np.array_equal(a, b):
                        rows = np.nonzero((a != b).reshape(e - o, -1).any(axis=1))[0]
                        bad_cols.setdefault(k, (o + int(rows[0]), 0))
                        bad_cols[k] = (bad_cols[k][0], bad_cols[k][1] + len(rows))
                for k in LABELS + DESCRIBE:
                    a, b = fa[k][o:e], fb[k][o:e]
                    diff_label[k] += int((a != b).reshape(e - o, -1).any(axis=1).sum())
            if bad_cols:
                for k, (row, cnt) in bad_cols.items():
                    print(f"★ {sp}: 列 {k} が行 {row:,} から食い違う (計 {cnt:,} 行)")
                bad += 1
            else:
                print(f"  {sp}: {n:,} 行、{len(SAME)} 列すべて一致")
            print("    ラベル修正などで変わった行の割合 (閂ではない): " +
                  ", ".join(f"{k.replace('target_', '')} {v / n:.4%}" for k, v in diff_label.items()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
