"""danger 頭の弱さが **どこに集中しているか** を切り分ける。

【前段 2026-08-29】danger_head_audit.py で分かったこと:
  - 頭は潰れていない。較正は良い (予測平均 0.0060 / 実際 0.0059)。
  - しかし AUC は、全局面 0.907 に対し **聴牌者が居る局面では 0.768**。
    全体の高さは「誰も聴牌していないので全部安全」という易しい多数派で
    水増しされているだけだった。罰が予算を使うのは後者だけ。

【切り分けたい仮説】0.768 の内訳:
  (a) 立直者には当てられるが、ダマ聴には当てられない
      -> 罰を立直者だけに掛ける。**再学習不要の旋回で済む**。
  (b) 立直でも当てられない
      -> 予測精度そのものが主戦場。再学習の話になる。

【立直フラグの復元】mjai_parser._oracle_labels は
danger = waits x (立直 1.0 / 非立直 0.6) なので、waits>0 の所で
danger/waits を見れば立直かどうかが分かる。ラベルだけで復元できる。

【もう 1 つ見るもの】AUC は解釈しづらいので、聴牌者が居る局面で
「予測の上位 k 牌の中に本当の当たり牌が入っているか」も出す。
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from danger_head_audit import auc
from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v3/val_dataset.h5")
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

    D, W, T, DT = [], [], [], []
    with torch.no_grad():
        for s in range(0, n, cli.batch):
            b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
            st = torch.stack([x["state_2d"] for x in b]).to(device)
            cv = torch.stack([x["cond_vec"] for x in b]).to(device)
            sq = torch.stack([x["seq_hist"] for x in b]).to(device)
            _, _, _, dg, wt = model(st, cv, sq, rl_mode=False)
            D.append(torch.sigmoid(dg.float()).cpu().numpy())
            W.append(torch.sigmoid(wt.float()).cpu().numpy())
            T.append(torch.stack([x["target_danger"] for x in b]).numpy())
            DT.append(torch.stack([x["target_waits"] for x in b]).numpy())
            if s % (cli.batch * 40) == 0:
                print(f"  {s:,}/{n:,}", flush=True)

    d_pred = np.concatenate(D).reshape(-1, 3, 34)
    w_pred = np.concatenate(W).reshape(-1, 3, 34)
    d_true = np.concatenate(T).reshape(-1, 3, 34)
    w_true = np.concatenate(DT).reshape(-1, 3, 34)

    # 立直フラグの復元: waits>0 の所の danger/waits が 1.0 なら立直、0.6 ならダマ
    ratio = np.zeros(d_true.shape[:2])
    has = w_true.sum(axis=2) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(w_true > 0, d_true / np.maximum(w_true, 1e-9), np.nan)
    ratio = np.nanmax(np.where(np.isnan(r), -1, r), axis=2)
    riichi = has & (ratio > 0.8)
    damaten = has & (ratio > 0) & (ratio <= 0.8)
    print()
    print(f"聴牌している (家, 局面) の組: {int(has.sum()):,} "
          f"/ うち立直 {int(riichi.sum()):,} ({riichi.sum()/max(1,has.sum())*100:.1f}%) "
          f"/ ダマ {int(damaten.sum()):,}")

    print()
    print("=" * 66)
    print("【A】1 家ずつ見る。その家が聴牌している所だけで、当たり牌を当てられるか")
    print("=" * 66)
    for label, mask in (("立直", riichi), ("ダマ聴", damaten), ("聴牌 全部", has)):
        if mask.sum() < 50:
            continue
        p = d_pred[mask].reshape(-1)          # (該当する家の数, 34) -> 平坦
        y = (w_true[mask] > 0).reshape(-1)
        pw = w_pred[mask].reshape(-1)
        print(f"  {label:8s} n={int(mask.sum()):6,} 家   "
              f"danger AUC {auc(p, y):.4f}   waits AUC {auc(pw, y):.4f}   "
              f"当たり牌率 {y.mean()*100:.1f}%")

    print()
    print("=" * 66)
    print("【B】上位 k 牌に本当の当たり牌が入っているか (その家が聴牌している所)")
    print("=" * 66)
    for label, mask in (("立直", riichi), ("ダマ聴", damaten)):
        if mask.sum() < 50:
            continue
        p = d_pred[mask]                       # (m, 34)
        y = w_true[mask] > 0
        order = np.argsort(-p, axis=1)
        line = [f"  {label:8s} n={int(mask.sum()):6,}"]
        for k in (1, 3, 5, 8):
            top = np.take_along_axis(y, order[:, :k], axis=1)
            line.append(f"top{k} {top.any(axis=1).mean()*100:5.1f}%")
        # 当てずっぽうの基準線: 当たり牌の枚数から計算した期待値
        nw = y.sum(axis=1)
        chance = [1 - np.prod([(34 - nw - i) / (34 - i) for i in range(k)], axis=0).mean()
                  for k in (1, 3, 5, 8)]
        line.append("| 偶然 " + " ".join(f"{c*100:.1f}%" for c in chance))
        print("   ".join(line))

    print()
    print("=" * 66)
    print("【C】評価が使う 34 次元の形で、立直者が居る/居ないに分けて")
    print("=" * 66)
    any_r = riichi.any(axis=1)
    any_t = has.any(axis=1)
    for label, m in (("立直者が居る", any_r),
                     ("聴牌者は居るが立直は無い", any_t & ~any_r),
                     ("誰も聴牌していない", ~any_t)):
        if m.sum() < 50:
            continue
        a = d_pred[m].sum(1).reshape(-1)
        b = d_true[m].sum(1).reshape(-1)
        val = auc(a, b) if (b > 0).any() and (b == 0).any() else float("nan")
        print(f"  {label:26s} 局面 {int(m.sum()):6,} ({m.mean()*100:4.1f}%)  "
              f"AUC {val:.4f}  予測平均 {a.mean():.4f} / 実際 {b.mean():.4f}")

    print()
    print("=" * 66)
    print("【D】立直者だけに罰を絞ったら信号はどう変わるか (机上)")
    print("=" * 66)
    # 立直者の枠だけ残した予測 / 真値
    rmask = riichi[:, :, None]
    a_all = d_pred.sum(1).reshape(-1)
    a_r = (d_pred * rmask).sum(1).reshape(-1)
    b_all = d_true.sum(1).reshape(-1)
    b_r = (d_true * rmask).sum(1).reshape(-1)
    print(f"  全員を対象:   AUC(予測 vs 真の全危険) {auc(a_all, b_all):.4f}")
    print(f"  立直者のみ:   AUC(予測 vs 真の立直危険) {auc(a_r, b_r):.4f}")
    print(f"  立直者のみの予測で、真の **全** 危険を当てにいくと {auc(a_r, b_all):.4f}")
    print("  -> 3 行目が 1 行目を上回るなら、罰を立直者に絞る方が総合的に鋭い。")


if __name__ == "__main__":
    main()
