"""2 つのチェックポイントの danger 頭を、**同じ (局面,家) の組の上で** 突き合わせる。

【なぜ要るか 2026-09-10】precision_probe.py は 1 つの重みについて
precision@k を出すだけで、2 つを比べるときは非対応の 2 つの数を
目で見比べることになる。v3 0.1783 対 v4 0.1932 の差 +0.0149 に対し、
非対応の SE は約 0.0073 (z≒2.0) —— **この規模で断定してはいけない**。

同じ組の上で当たり外れを 1 件ずつ突き合わせれば、両者が同時に当てた
(あるいは同時に外した) 組は差に寄与しなくなり、SE が大きく下がる。
第十九段で学んだのと同じ理屈 (対応を取れば配牌の運が相殺される) を
離線の測定に適用する。

【なぜこれが重要な数字なのか】
第三十二章: オラクル danger (完璧な予測) は順位 -0.2783 で、
  確認済みの唯一の改善 (λ=20 の -0.0331) の 8 倍以上。**識別済みで最大の梃子。**
第四十一章: precision@1 を 0.169 -> 0.30 に上げると順位 -0.037 に相当。
第四十二章: それを上げる **安い手段は全部死んだ**。
  「残る梃子は trunk そのものを変えることだけで、それは 152 時間がやっていること」
  —— その 152 時間 (第十八段) は走り終わっている。**まだ誰も測っていない。**

【限界を先に書く】precision@1 は第四十二章が「篩であって判定器ではない」と
書いた道具で、適用範囲は加法的な補正・λ=4 の周辺に限られる。
ここで差が出ても「順位が上がる」ことの証明にはならない。
順位で言うには対局で測るしかない (いまなら 0.02 を z=3 で 2.7 時間)。
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from models import SmartMahjongMultiTaskNet
from rl_ppo_trainer import infer_net_config
from supervised_trainer import MahjongSupervisedDataset


def load_model(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    cfg = infer_net_config(state)
    m = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **cfg)
    m.load_state_dict(state)          # strict のまま。読めたことが構成推定の証拠
    m.eval().to(device)
    return m, cfg


def danger_of(model, ds, idxs, device, batch):
    out = []
    with torch.no_grad():
        for s in range(0, len(idxs), batch):
            b = [ds[int(i)] for i in idxs[s:s + batch]]
            st = torch.stack([x["state_2d"] for x in b]).to(device)
            cv = torch.stack([x["cond_vec"] for x in b]).to(device)
            sq = torch.stack([x["seq_hist"] for x in b]).to(device)
            _, _, _, dg, _ = model(st, cv, sq, rl_mode=False)
            out.append(torch.sigmoid(dg.float()).cpu().numpy().reshape(-1, 3, 34))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", default="sl_baseline_frozen.pth")
    ap.add_argument("--ckpt-b", default="sl_baseline_frozen_v4.pth")
    ap.add_argument("--label-a", default="v3")
    ap.add_argument("--label-b", default="v4")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=256)
    cli = ap.parse_args()

    try:
        import torch_directml
        device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
    except Exception:
        device = torch.device("cpu")

    ds = MahjongSupervisedDataset(cli.data, is_train=False)
    n = min(cli.n, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    print(f"デバイス {device} / {n:,} 件")

    ma, ca = load_model(cli.ckpt_a, device)
    mb, cb = load_model(cli.ckpt_b, device)
    print(f"  A = {cli.label_a}  {ca}")
    print(f"  B = {cli.label_b}  {cb}")

    # 真の待ちは重みに依らないので 1 度だけ集める
    WT = []
    for s in range(0, n, cli.batch):
        b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
        WT.append(torch.stack([x["target_waits"] for x in b]).numpy().reshape(-1, 3, 34))
    wt = np.concatenate(WT) > 0

    print("  A を評価中...", flush=True)
    da = danger_of(ma, ds, idxs, device, cli.batch)
    print("  B を評価中...", flush=True)
    db = danger_of(mb, ds, idxs, device, cli.batch)

    m = wt.any(axis=2).reshape(-1)
    y = wt.reshape(-1, 34)[m]
    A = da.reshape(-1, 34)[m]
    B = db.reshape(-1, 34)[m]
    nw = y.sum(axis=1)
    N = len(y)
    print(f"聴牌している (局面,家) の組 {N:,} / 待ちの平均 {nw.mean():.2f} 枚")
    print()

    print("=" * 78)
    print("【対応のある precision@k】同じ組の上で 1 件ずつ突き合わせる")
    print("=" * 78)
    print(f"  {'k':>3s} {'A':>8s} {'B':>8s} {'B-A':>9s} {'SE':>8s} {'z':>7s} "
          f"{'B のみ的中':>10s} {'A のみ的中':>10s}")
    for k in (1, 2, 3, 5, 8):
        oa = np.argsort(-A, axis=1)[:, :k]
        ob = np.argsort(-B, axis=1)[:, :k]
        ha = np.take_along_axis(y, oa, axis=1).sum(axis=1) / k
        hb = np.take_along_axis(y, ob, axis=1).sum(axis=1) / k
        d = hb - ha
        mean = d.mean()
        sd = d.std(ddof=1)
        se = sd / math.sqrt(N)
        z = mean / se if se > 0 else float("nan")
        # k=1 のときは 0/1 なので食い違い数がそのまま McNemar の b,c になる
        bonly = int(((hb > ha)).sum())
        aonly = int(((ha > hb)).sum())
        print(f"  {k:3d} {ha.mean():8.4f} {hb.mean():8.4f} {mean:+9.4f} {se:8.4f} "
              f"{z:+7.2f} {bonly:10,} {aonly:10,}")

    # 99% 区間は k=1 について出す (第四十一章の換算がこの量に紐づいている)
    oa = np.argsort(-A, axis=1)[:, :1]
    ob = np.argsort(-B, axis=1)[:, :1]
    ha = np.take_along_axis(y, oa, axis=1).sum(axis=1).astype(float)
    hb = np.take_along_axis(y, ob, axis=1).sum(axis=1).astype(float)
    d = hb - ha
    mean, se = d.mean(), d.std(ddof=1) / math.sqrt(N)
    lo, hi = mean - 2.576 * se, mean + 2.576 * se
    print()
    print(f"  precision@1 の差 (B-A) の 99% 区間 [{lo:+.4f}, {hi:+.4f}]")
    print()
    print("  ※ precision@1 は篩であって判定器ではない (第四十二章)。")
    print("     ここで差が出ても順位が上がることの証明にはならない。")
    print("     順位で言うには対局で測る必要がある。")


if __name__ == "__main__":
    main()
