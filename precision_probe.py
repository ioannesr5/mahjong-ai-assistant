"""danger 頭の **高信頼域の精度 (precision@k)** を測る。

【なぜ AUC ではないのか 2026-08-30】
第十段: 無作為に劣化させたオラクル (AUC 0.910) は順位 -0.1896、
本物の danger 頭 (AUC 0.9074) は -0.0171。**AUC が同じで 11 倍違う。**
第三十八章で「目標は AUC ではなく高信頼域の精度」と書き換えたが、
その precision@k を **まだ実測していない**。
「top8 命中率 71.3%、待ちは平均 1.8 枚だから precision は 20% 程度」は
私の暗算であって測定ではない。ここで測る。

【上限があることに注意】待ちが平均 1.8 枚しかないので、
k=8 で取ると precision の理論上限は 1.8/8 = 22.5% でしかない。
だから precision@k は **その k での理論上限と並べて** 読まないと意味が無い。
達成率 = precision@k / 上限 が、頭の実力を表す。

【劣化オラクルとの対応】劣化は待ちの集合ごと差し替えるので
  precision = keep * 1.0 + (1-keep) * (1.8/34)
となる。第十段の 4 点 (keep 0.8/0.9/0.95/1.0) と突き合わせれば、
precision と順位の関係が引ける。
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from models import SmartMahjongMultiTaskNet
# 構成推定は 1 箇所に持つ。compare_checkpoints.py にも同じ考えの
# infer_config() があるが、定義を増やすと片方だけ直す事故が起きる。
from rl_ppo_trainer import infer_net_config
from supervised_trainer import MahjongSupervisedDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v3/val_dataset.h5")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    cli = ap.parse_args()

    payload = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    # 【構成は重みから読む 2026-09-10】既定の旗で組むと、第十八段の v4
    # (value_classes=4 + aux_dealin + aux_outcome) が strict で落ちて
    # 測れない。旗を人が並べる形にはしない —— 取り違えたまま
    # strict=False で読むと **黙って一部が初期値のまま** になり、
    # 意味の無い precision が出る。読めたこと自体が構成推定の証拠になる。
    cfg = infer_net_config(state)
    print(f"  構成 {cfg}")
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **cfg)
    model.load_state_dict(state)      # strict のまま
    model.eval()
    try:
        import torch_directml
        device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
    except Exception:
        device = torch.device("cpu")
    model.to(device)

    ds = MahjongSupervisedDataset(cli.data, is_train=False)
    n = min(cli.n, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    print(f"デバイス {device} / {n:,} 件")

    DP, WT = [], []
    with torch.no_grad():
        for s in range(0, n, cli.batch):
            b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
            st = torch.stack([x["state_2d"] for x in b]).to(device)
            cv = torch.stack([x["cond_vec"] for x in b]).to(device)
            sq = torch.stack([x["seq_hist"] for x in b]).to(device)
            _, _, _, dg, _ = model(st, cv, sq, rl_mode=False)
            DP.append(torch.sigmoid(dg.float()).cpu().numpy().reshape(-1, 3, 34))
            WT.append(torch.stack([x["target_waits"] for x in b]).numpy().reshape(-1, 3, 34))
            if s % (cli.batch * 40) == 0:
                print(f"  {s:,}/{n:,}", flush=True)

    dp = np.concatenate(DP)      # (N,3,34)
    wt = np.concatenate(WT) > 0  # (N,3,34) 真の待ち
    has = wt.any(axis=2)         # その家が聴牌しているか
    m = has.reshape(-1)
    d = dp.reshape(-1, 34)[m]
    y = wt.reshape(-1, 34)[m]
    nw = y.sum(axis=1)
    print(f"聴牌している (局面,家) の組 {len(d):,} / 待ちの平均 {nw.mean():.2f} 枚")
    print()
    print("=" * 76)
    print("【1】その家が聴牌している所での precision@k")
    print("=" * 76)
    print(f"  {'k':>3s} {'precision':>10s} {'その k の上限':>13s} {'達成率':>8s} "
          f"{'偶然':>8s} {'偶然比':>8s}")
    for k in (1, 2, 3, 5, 8):
        order = np.argsort(-d, axis=1)[:, :k]
        hit = np.take_along_axis(y, order, axis=1).sum(axis=1)
        prec = float((hit / k).mean())
        cap = float(np.minimum(nw, k).mean() / k)     # 待ちが k より少なければ上限も下がる
        chance = float(nw.mean() / 34)
        print(f"  {k:3d} {prec:10.4f} {cap:13.4f} {prec/cap:7.1%} "
              f"{chance:8.4f} {prec/chance:7.2f}x")

    print()
    print("=" * 76)
    print("【2】劣化オラクルの precision (第十段の 4 点と対応する)")
    print("=" * 76)
    base = float(nw.mean() / 34)
    print(f"  {'keep':>6s} {'precision':>10s} {'第十段の順位':>14s}")
    for keep, rank in ((0.80, -0.1896), (0.90, -0.2412), (0.95, -0.2575), (1.00, -0.2783)):
        p = keep * 1.0 + (1 - keep) * base
        print(f"  {keep:6.2f} {p:10.4f} {rank:14.4f}")
    print()
    print("  本物の頭の precision を上の表から読み、この 4 点と比べれば、")
    print("  precision が順位を説明できる量なのかが分かる。")


if __name__ == "__main__":
    main()
