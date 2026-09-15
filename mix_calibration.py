"""真値と予測を α で混ぜたとき、**予測精度がどこまで上がったことになるか** を測る。

【何のために 2026-08-30】
第三十五章で残した問い:danger 頭の AUC が 0.77 から 0.85 に上がったら
順位はどれだけ動くか。今わかっているのは AUC≈0.77 (予測) と AUC=1.0 (真値) の
両端だけで、間が無い。SL の作り直しは 152 時間かかるので、
**間の傾きを知らずに着手すべきではない**。

【混ぜ方に改造は要らない】評価側は
    p_out - λ_pred * d_pred - λ_orc * d_true
と 2 つの補正を **足し算** で掛けている (wrapper の中と外)。
λ_pred = λ(1-α)、λ_orc = λα と置けば
    p_out - λ * [(1-α) d_pred + α d_true]
になり、これはそのまま混合である。走行中の rl_ppo_trainer.py を
書き換えずに済む (spawn が読み直すので触るのは危険だった)。

【この台本が出すもの】α ごとに
  - 34 次元での AUC (全局面 / 聴牌者が居る局面)
  - λ=4 のときの介入強度 (打牌が変わる割合) と、選んだ牌の真の危険度
α=0 が第三十三章の予測 (全 0.907 / 聴牌 0.77 前後)、α=1 が真値 (1.0) に
なることを確認できれば、目盛りが繋がったことになる。
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from danger_head_audit import auc
from intervention_strength import corr54
from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lam", type=float, default=4.0, help="介入強度を測るときの λ")
    cli = ap.parse_args()

    payload = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    model.load_state_dict(state)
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
    print(f"デバイス {device} / {n:,} 件 / λ={cli.lam}")

    L, M, DP, DT, TN = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, n, cli.batch):
            b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
            keep = [j for j, x in enumerate(b) if int(x["decision_type"]) == 0]
            if not keep:
                continue
            b = [b[j] for j in keep]
            st = torch.stack([x["state_2d"] for x in b]).to(device)
            cv = torch.stack([x["cond_vec"] for x in b]).to(device)
            sq = torch.stack([x["seq_hist"] for x in b]).to(device)
            p, _, tp, dg, _ = model(st, cv, sq, rl_mode=False)
            L.append(p.float().cpu().numpy())
            M.append(torch.stack([x["legal_mask"] for x in b]).numpy())
            DP.append(torch.sigmoid(dg.float()).cpu().numpy().reshape(-1, 3, 34).sum(1))
            DT.append(torch.stack([x["target_danger"] for x in b]).numpy().reshape(-1, 3, 34).sum(1))
            TN.append(torch.stack([x["target_tenpai"] for x in b]).numpy())
            if s % (cli.batch * 40) == 0:
                print(f"  {s:,}/{n:,}", flush=True)

    logits = np.concatenate(L)
    mask = np.concatenate(M)
    d_pred = np.concatenate(DP)
    d_true = np.concatenate(DT)
    tenpai = np.concatenate(TN)
    W = logits.shape[1]
    masked = logits + (1.0 - mask) * -1e9
    base = masked.argmax(1)
    any_t = (tenpai > 0).any(axis=1)
    print(f"打牌の局面 {len(logits):,} 件 / 聴牌者が居る局面 {any_t.mean()*100:.1f}%")

    def sel_true_danger(choice: np.ndarray) -> float:
        idx = choice.copy()
        idx[idx == 34] = 4
        idx[idx == 35] = 13
        idx[idx == 36] = 22
        ok = idx < 34
        return float(d_true[np.arange(len(idx))[ok], idx[ok]].mean())

    base_dg = sel_true_danger(base)
    print(f"補正なしの、選んだ牌の真の危険度 {base_dg:.5f}")
    print()
    print("=" * 78)
    print("α = 真値の混合比 (0 = 予測のみ / 1 = 完全なオラクル)")
    print("=" * 78)
    print(f"  {'α':>5s} {'λ_pred':>7s} {'λ_orc':>7s} | "
          f"{'AUC 全体':>9s} {'AUC 聴牌時':>11s} | {'変わる手':>8s} {'危険度':>8s} {'基線比':>7s}")

    y_all = (d_true > 0).reshape(-1)
    y_t = (d_true[any_t] > 0).reshape(-1)
    for a in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
        d_mix = (1 - a) * d_pred + a * d_true
        auc_all = auc(d_mix.reshape(-1), y_all)
        auc_t = auc(d_mix[any_t].reshape(-1), y_t)
        new = (masked - cli.lam * corr54(d_mix, W)).argmax(1)
        ch = float((new != base).mean())
        dg = sel_true_danger(new)
        print(f"  {a:5.2f} {cli.lam*(1-a):7.2f} {cli.lam*a:7.2f} | "
              f"{auc_all:9.4f} {auc_t:11.4f} | {ch*100:7.2f}% {dg:8.5f} {dg/base_dg:6.3f}x")

    print()
    print("  α=0 が第三十三章の予測の値 (全体 0.907 / 聴牌時 0.77 前後) に、")
    print("  α=1 が 1.0 になっていれば、目盛りが繋がっている。")


if __name__ == "__main__":
    main()
