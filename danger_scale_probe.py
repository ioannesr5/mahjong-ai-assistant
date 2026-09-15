"""danger 頭の出力の大きさを実測する。lambda をいくら取るべきかを logit の量綱から決めるため。

【なぜ測るか 2026-08-28】
評価では p_out から lambda * sum_k sigmoid(danger[k]) を引いている。
lambda=20 で基線を上回り、lambda=50 では大きく悪化した。
補正項の実際の大きさを知らないまま lambda を掃くのは、単位の分からない
つまみを回しているのと同じなので、ここで両者の量綱を揃えて見る。
"""
from __future__ import annotations
import numpy as np, torch
from torch.utils.data import DataLoader
from supervised_trainer import MahjongSupervisedDataset
from rl_ppo_trainer import load_policy_state
from models import SmartMahjongMultiTaskNet

def main() -> None:
    torch.set_num_threads(4)          # 評価が 10 プロセス走っているので控えめに
    ds = MahjongSupervisedDataset("data_v4/val_dataset.h5")
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    net.load_state_dict(load_policy_state("sl_baseline_frozen.pth")[1]); net.eval()

    d_sums, top_gaps, dis_at_action = [], [], []
    seen = 0
    with torch.no_grad():
        for b in dl:
            p, v, tenpai, danger, _ = net(b["state_2d"], b["cond_vec"], b["seq_hist"], True)
            d34 = torch.sigmoid(danger.float()).reshape(danger.shape[0], 3, 34).sum(1)
            mask = b["legal_mask"]
            masked = p.float() + (1.0 - mask) * -1e9
            top2 = masked.topk(2, dim=-1).values
            d_sums.append(d34.reshape(-1).numpy())
            top_gaps.append((top2[:, 0] - top2[:, 1]).numpy())
            act = b["target_action"]
            sel = act < 34
            if bool(sel.any()):
                dis_at_action.append(d34[sel, act[sel]].numpy())
            seen += p.shape[0]
            if seen >= 4000:
                break

    d = np.concatenate(d_sums); g = np.concatenate(top_gaps)
    a = np.concatenate(dis_at_action) if dis_at_action else np.array([0.0])
    q = lambda x, pp: float(np.quantile(x, pp))
    print(f"標本 {seen} 局面")
    print("\n[danger 合計 = sum_k sigmoid(danger)]  範囲は 0..3")
    print(f"  平均 {d.mean():.4f}  中央 {q(d,.5):.4f}  "
          f"25% {q(d,.25):.4f}  75% {q(d,.75):.4f}  95% {q(d,.95):.4f}  最大 {d.max():.4f}")
    print("\n[実際に打たれた牌の danger 合計]")
    print(f"  平均 {a.mean():.4f}  中央 {q(a,.5):.4f}  95% {q(a,.95):.4f}")
    print("\n[方策 logit の 1 位と 2 位の差]  補正がこれを超えると打牌が変わりうる")
    print(f"  平均 {g.mean():.4f}  中央 {q(g,.5):.4f}  "
          f"25% {q(g,.25):.4f}  10% {q(g,.10):.4f}  5% {q(g,.05):.4f}")
    dd = q(d, .75) - q(d, .25)
    print(f"\n[補正が 1 位を覆すのに要る lambda の目安]  danger の四分位幅 = {dd:.4f}")
    for pct in (0.05, 0.10, 0.25, 0.50, 0.75):
        print(f"  logit 差 {pct*100:>4.0f}% 分位 {q(g,pct):>8.3f}"
              f"  -> lambda ≈ {q(g,pct)/max(dd,1e-6):>8.2f}")

if __name__ == "__main__":
    main()
