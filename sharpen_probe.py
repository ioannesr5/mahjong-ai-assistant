"""danger 頭の出力を **尖らせる** と、オラクルに近づくのかを離線で測る。

【なぜこれを疑うか 2026-08-30】
第十段の内蔵検算が決定的な否定を出した。無作為に劣化させたオラクルを
AUC 0.910 まで落としても順位は -0.1896。一方、本物の danger 頭は
AUC 0.9074 とほぼ同じ精度なのに -0.0171 しか出ない。**11 倍違う。**
AUC が同じで結果が違う以上、**順位を決めているのは AUC ではない**。

残る違いは分布の形である:
  - 劣化オラクル: 少数の牌に 1.0 / 0.6、他は厳密に 0 (疎で確信がある)
  - danger 頭    : 全部の牌に薄く小さい値 (中央値 0.0012、弥漫していて確信が無い)

第三十三章で「較正が良い」と褒めた性質の裏返しでもある。放銃は 1 打あたり
1〜2% の事象なので、較正の良い予測器は小さい値しか出さない。**構造的に
「この牌は必ず当たる」と言えない。** オラクルはそれを言える。

【この台本が試すこと】頭の順序はそのままに、形だけオラクル風にする:
  聴牌頭が「その家は聴牌」と言う家について、danger 頭の上位 k 牌を
  1.0 (立直) / 0.6 相当に立て、残りを 0 にする。
これで AUC はほぼ変わらない (順序を保つので) が、形は疎で確信のあるものになる。
離線の指標が劣化オラクル側に寄れば、**再学習せずに使える旋回**になる。
寄らなければ、順序そのものが足りないということになる。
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
    ap.add_argument("--data", default="data_v3/val_dataset.h5")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--tenpai-th", type=float, default=0.5)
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
    print(f"デバイス {device} / {n:,} 件 / λ={cli.lam} / 聴牌閾値 {cli.tenpai_th}")

    L, M, DP, DT, TP = [], [], [], [], []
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
            DP.append(torch.sigmoid(dg.float()).cpu().numpy().reshape(-1, 3, 34))
            TP.append(torch.sigmoid(tp.float()).cpu().numpy())
            DT.append(torch.stack([x["target_danger"] for x in b]).numpy().reshape(-1, 3, 34))
            if s % (cli.batch * 40) == 0:
                print(f"  {s:,}/{n:,}", flush=True)

    logits = np.concatenate(L)
    mask = np.concatenate(M)
    dp3 = np.concatenate(DP)          # (N,3,34) 予測
    dt3 = np.concatenate(DT)          # (N,3,34) 真値
    tp = np.concatenate(TP)           # (N,3)   聴牌の予測
    W = logits.shape[1]
    masked = logits + (1.0 - mask) * -1e9
    base = masked.argmax(1)
    d_true34 = dt3.sum(1)
    y = (d_true34 > 0).reshape(-1)
    print(f"打牌の局面 {len(logits):,} 件")

    def sel_dg(choice):
        idx = choice.copy()
        idx[idx == 34] = 4; idx[idx == 35] = 13; idx[idx == 36] = 22
        ok = idx < 34
        return float(d_true34[np.arange(len(idx))[ok], idx[ok]].mean())

    base_dg = sel_dg(base)

    def evaluate(name, d34, lam):
        new = (masked - lam * corr54(d34, W)).argmax(1)
        ch = float((new != base).mean())
        dg = sel_dg(new)
        a = auc(d34.reshape(-1), y)
        print(f"  {name:26s} AUC {a:.4f}  変える手 {ch*100:6.2f}%  "
              f"危険度 {dg:.5f} ({dg/base_dg:.3f}x)  削減 {(1-dg/base_dg)*100:5.1f}%")
        return ch, dg

    print()
    print("=" * 84)
    print(f"補正なしの危険度 {base_dg:.5f}")
    print("=" * 84)
    evaluate("予測そのまま", dp3.sum(1), cli.lam)
    for lam2 in (8.0, 16.0):
        evaluate(f"予測そのまま λ={lam2:g}", dp3.sum(1), lam2)
    evaluate("真値 (オラクル)", d_true34, cli.lam)

    print()
    print("  --- 順序は保ったまま、形だけオラクル風に尖らせる ---")
    tenpai = tp > cli.tenpai_th
    print(f"  聴牌と判定された (局面,家) の組は全体の {tenpai.mean()*100:.1f}%")
    for k in (1, 2, 3, 5, 8):
        sharp = np.zeros_like(dp3)
        for r in range(3):
            d = dp3[:, r, :]
            top = np.argsort(-d, axis=1)[:, :k]
            m = np.zeros_like(d)
            np.put_along_axis(m, top, 1.0, axis=1)
            # 立直かどうかは分からないので、ラベルの平均的な重み 0.8 を使う
            sharp[:, r, :] = m * tenpai[:, r:r+1] * 0.8
        evaluate(f"尖らせ top{k}", sharp.sum(1), cli.lam)

    print()
    print("  尖らせた版が「真値」の削減率に近づけば、形が効いていることになる。")
    print("  近づかなければ、順序そのものが足りない (再学習が要る) ということ。")


if __name__ == "__main__":
    main()
