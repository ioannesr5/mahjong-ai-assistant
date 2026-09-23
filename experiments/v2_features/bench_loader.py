"""
学習の入力を作る側 (h5 の読み + 花色置換) の吞吐を、読み過程の数ごとに測る。

  python experiments/v2_features/bench_loader.py --data data_v2p --workers 6,12,16,24 --batches 60

【なぜ要るか 2026-09-24】第三十段で v2 の腕は 410 サンプル/秒、v1 は 817 だった。
GPU ではなく読み側が詰まっている疑いがあるので、モデルを一切動かさずに読みだけを測る。
学習器と同じ経路 (MahjongSupervisedDataset + ResumableRandomSampler + DataLoader) を使う。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from supervised_trainer import MahjongSupervisedDataset, ResumableRandomSampler  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v2p")
    ap.add_argument("--workers", default="6,12,16,24")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--batches", type=int, default=60, help="測る batch 数 (最初の 10 は暖機として捨てる)")
    ap.add_argument("--seed", type=int, default=20260818)
    cli = ap.parse_args()

    path = os.path.join(ROOT, cli.data, "train_dataset.h5")
    print(f"{path}  batch {cli.batch}  計る batch 数 {cli.batches} (暖機 10)")
    for w in [int(x) for x in cli.workers.split(",")]:
        ds = MahjongSupervisedDataset(path, is_train=True, seed=cli.seed)
        loader = DataLoader(ds, batch_size=cli.batch, sampler=ResumableRandomSampler(len(ds), seed=cli.seed),
                            num_workers=w, pin_memory=True, persistent_workers=w > 0, drop_last=True)
        it = iter(loader)
        for _ in range(10):
            next(it)
        t0 = time.perf_counter()
        n = 0
        for _ in range(cli.batches):
            b = next(it)
            n += b["target_action"].shape[0]
        dt = time.perf_counter() - t0
        print(f"  workers {w:3d}: {n / dt:8.1f} サンプル/秒  ({dt / cli.batches * 1e3:6.1f} ms/batch)", flush=True)
        del it, loader, ds
    return 0


if __name__ == "__main__":
    sys.exit(main())
