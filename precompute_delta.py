"""TD 残差 delta を先に計算して 1 列として持っておく。

【なぜ要るか】
delta_t = V(s_{t+1}) - V(s_t) は「同じ打ち手の次の決定」を要求する。
学習時の DataLoader はランダム抽出なので隣の手に手が届かない。
そこで **順番に読んで先に計算し、元の索引に対応する配列として保存する**。

V は凍結ベースラインで計算するので学習中に変わらない。一度計算すれば使い回せる。

【なぜ全量ではないか】
105,742,269 件を通すと現実的でない時間がかかる。学習は 20,000 step x
batch 512 = 10.24M サンプルしか見ないので、それを覆う量だけ作れば足りる。
先頭から連続で取る (h5 のランダム読みは遅い)。局の途中で切れるのは
末尾の 1 局だけなので影響は無視できる。
"""
from __future__ import annotations
import argparse, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from awr_trainer import (
    TemporalDataset, build_net, load_sl_weights, rewards_from_batch,
    _td_residual, SL_INIT,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v3")
    ap.add_argument("--split", default="train_dataset.h5")
    ap.add_argument("--init", default=SL_INIT)
    ap.add_argument("--out", default="delta_train.npy")
    ap.add_argument("--n", type=int, default=12_000_000, help="先頭から何件ぶん作るか")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--reward-mix", type=float, default=0.5)
    ap.add_argument("--device", choices=["auto", "cpu", "dml"], default="dml")
    ap.add_argument("--bench", type=int, default=0, help="この batch 数だけ回して速度を測る")
    args = ap.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        import torch_directml
        device = torch_directml.device()
    print(f"デバイス: {device}")

    ds = TemporalDataset(os.path.join(args.data, args.split), is_train=False)
    print(f"データ {len(ds):,} 件  作る量 {min(args.n, len(ds)):,} 件")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    net = build_net(device, load_sl_weights(args.init)).eval()

    cols = {k: [] for k in ("v", "r", "game", "kyoku", "step", "actor")}
    seen, t0 = 0, time.time()
    limit = args.bench if args.bench else None
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="V を計算", leave=False)):
            s2d = batch["state_2d"].to(device).float()
            cv = batch["cond_vec"].to(device).float()
            sq = batch["seq_hist"].to(device)
            _, v, _, _, _ = net(s2d, cv, sq, rl_mode=False)
            cols["v"].append(v.squeeze(-1).float().cpu().numpy())
            cols["r"].append(rewards_from_batch(batch, args.reward_mix, device).cpu().numpy())
            for src, dst in (("game_id", "game"), ("kyoku_id", "kyoku"),
                             ("step_id", "step"), ("actor", "actor")):
                cols[dst].append(batch[src].numpy())
            seen += len(batch["target_action"])
            if limit and i + 1 >= limit:
                break
            if seen >= args.n:
                break
    el = time.time() - t0
    print(f"\n{seen:,} 件 / {el:.0f} 秒 = {seen/el:,.0f} 件/秒")
    if args.bench:
        for total in (12_000_000, 30_000_000, len(ds)):
            print(f"  {total:>12,} 件なら {total/(seen/el)/3600:5.1f} 時間")
        return

    d = {k: np.concatenate(v) for k, v in cols.items()}
    V = d["v"].astype(np.float64)
    R = d["r"].astype(np.float64)
    order = np.lexsort((d["step"], d["actor"], d["kyoku"], d["game"]))
    kyoku_key = d["game"].astype(np.int64) * 1000 + d["kyoku"]
    seat_key = kyoku_key * 8 + d["actor"]
    delta = _td_residual(V, R, seat_key, order)

    np.save(args.out, delta.astype(np.float32))
    np.save(args.out.replace(".npy", "_v.npy"), V.astype(np.float32))
    print(f"{args.out} に {len(delta):,} 件を保存しました")
    print(f"  delta: 平均 {delta.mean():+.4f}  sd {delta.std():.4f}")
    print(f"  A_mc : 平均 {(R-V).mean():+.4f}  sd {(R-V).std():.4f}")
    sd = delta.std()
    for t in (0.3, 0.5, 0.8):
        print(f"  実効サンプル {t:.0%} -> beta {sd/np.sqrt(-np.log(t)):.3f}")


if __name__ == "__main__":
    main()
