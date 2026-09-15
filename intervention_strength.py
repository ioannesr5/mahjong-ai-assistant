"""λ ではなく **介入強度** で予測とオラクルを揃えるための離線測定。

【なぜ要るか 2026-08-29】
第三十二章で「34 次元の平均が 予測 0.0180 / 真値 0.0178 でほぼ同じだから
λ をそのまま比べられる」として第九段を組んだ。第三十四章で ρ がこれを否定した:
同じ λ=0.5 でも ρ は オラクル 0.925 / 予測 0.985 で、予測側はほとんど
打牌を変えていない。**平均を揃えても介入強度は揃わない。**
分布の形が違うため (オラクルは疎で 0 か 0.6/1.0、予測は薄く広がった小さい値)。

【この測定は対局を回さない】検証集合に `target_danger` があり、
これは評価側の `_true_danger34` と同じ量である
(どちらも mjai_parser._oracle_labels の waits x 立直 1.0/非立直 0.6 を 3 家で足したもの)。
だから GPU 1 本の前向きだけで、両者の
  - λ -> 変わる打牌の割合 (= 介入強度)
  - 選んだ牌の **真の危険度**
が出せる。16 worker の対局評価 (1 本 67 分) は要らない。

【何が分かるか】
1. 「オラクル λ=0.5 は予測の λ=いくつに相当するか」— 対照の設計に直接使う
2. **同じ介入強度で揃えたときに、選んだ牌の真の危険度がどれだけ違うか**
   これが「予測の質」そのもので、順位に効く量の代理になる。
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset


def corr54(d34: np.ndarray, width: int) -> np.ndarray:
    """34 牌の危険度を、方策の出力次元に合わせた罰ベクトルにする。

    評価側と同じ形にすること (rl_ppo_trainer.py の予測側 / オラクル側の両方):
    先頭 34 が打牌、34..36 が赤 5 (5m/5p/5s = index 4/13/22 を写す)、残りは 0。
    """
    out = np.zeros((d34.shape[0], width), dtype=np.float32)
    out[:, :34] = d34
    out[:, 34] = d34[:, 4]
    out[:, 35] = d34[:, 13]
    out[:, 36] = d34[:, 22]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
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
    print(f"デバイス {device} / {cli.data} 全 {len(ds):,} から {n:,} 件")

    L, M, DP, DT = [], [], [], []
    with torch.no_grad():
        for s in range(0, n, cli.batch):
            b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
            # 打牌の局面だけ。罰は先頭 37 次元にしか掛からないので他は変わりようがない。
            keep = [j for j, x in enumerate(b) if int(x["decision_type"]) == 0]
            if not keep:
                continue
            b = [b[j] for j in keep]
            st = torch.stack([x["state_2d"] for x in b]).to(device)
            cv = torch.stack([x["cond_vec"] for x in b]).to(device)
            sq = torch.stack([x["seq_hist"] for x in b]).to(device)
            p, _, _, dg, _ = model(st, cv, sq, rl_mode=False)
            L.append(p.float().cpu().numpy())
            M.append(torch.stack([x["legal_mask"] for x in b]).numpy())
            DP.append(torch.sigmoid(dg.float()).cpu().numpy().reshape(-1, 3, 34).sum(1))
            DT.append(torch.stack([x["target_danger"] for x in b]).numpy().reshape(-1, 3, 34).sum(1))
            if s % (cli.batch * 40) == 0:
                print(f"  {s:,}/{n:,}", flush=True)

    logits = np.concatenate(L)
    mask = np.concatenate(M)
    d_pred = np.concatenate(DP)
    d_true = np.concatenate(DT)
    W = logits.shape[1]
    print(f"打牌の局面 {len(logits):,} 件 / 出力 {W} 次元")

    masked = logits + (1.0 - mask) * -1e9
    base = masked.argmax(1)

    def sel_true_danger(choice: np.ndarray) -> float:
        """選んだ行動の **真の危険度**。打牌 (0..33) と赤 5 (34..36) を同じ牌に写す。"""
        idx = choice.copy()
        idx[idx == 34] = 4
        idx[idx == 35] = 13
        idx[idx == 36] = 22
        ok = idx < 34
        return float(d_true[np.arange(len(idx))[ok], idx[ok]].mean())

    base_danger = sel_true_danger(base)
    print(f"補正なしのとき、選んだ牌の真の危険度 平均 {base_danger:.5f}")

    rows = []
    for name, d34 in (("pred", d_pred), ("oracle", d_true)):
        c = corr54(d34, W)
        for lam in (0.1, 0.2, 0.5, 1, 2, 4, 8, 16, 20, 32, 64, 128):
            new = (masked - lam * c).argmax(1)
            changed = float((new != base).mean())
            rows.append((name, lam, changed, sel_true_danger(new)))

    print()
    print("=" * 72)
    print("【1】λ -> 介入強度 (打牌が変わる割合) と、選んだ牌の真の危険度")
    print("=" * 72)
    print(f"  {'側':7s} {'λ':>7s} {'変わる割合':>10s} {'選んだ牌の真の危険度':>20s}  {'基線比':>8s}")
    for name, lam, ch, dg in rows:
        print(f"  {name:7s} {lam:7g} {ch*100:9.2f}% {dg:20.5f}  {dg/base_danger:7.3f}x")

    print()
    print("=" * 72)
    print("【2】介入強度を揃えた対応表 — オラクルの λ は予測の λ いくつ分か")
    print("=" * 72)
    pred_rows = [(r[1], r[2], r[3]) for r in rows if r[0] == "pred"]
    orc_rows = [(r[1], r[2], r[3]) for r in rows if r[0] == "oracle"]
    p_ch = np.array([r[1] for r in pred_rows])
    p_lam = np.array([r[0] for r in pred_rows])
    p_dg = np.array([r[2] for r in pred_rows])
    print(f"  {'オラクル λ':>10s} {'強度':>8s} {'危険度':>9s} | "
          f"{'同強度の予測 λ':>14s} {'危険度':>9s} | {'危険度の削減比':>14s}")
    for lam, ch, dg in orc_rows:
        if ch <= p_ch.min() or ch >= p_ch.max():
            continue
        lam_eq = float(np.interp(ch, p_ch, p_lam))
        dg_eq = float(np.interp(ch, p_ch, p_dg))
        # 「基線からどれだけ危険度を削れたか」の比。1.0 なら予測はオラクルと同等。
        cut_o = base_danger - dg
        cut_p = base_danger - dg_eq
        ratio = cut_p / cut_o if cut_o > 1e-12 else float("nan")
        print(f"  {lam:10g} {ch*100:7.2f}% {dg:9.5f} | "
              f"{lam_eq:14.2f} {dg_eq:9.5f} | {ratio:13.1%}")
    print()
    print("  最後の列が、同じだけ打牌を変えたときに予測がオラクルの何割の")
    print("  危険度削減を達成しているか。これが「予測の質」の直接の尺度になる。")


if __name__ == "__main__":
    main()
