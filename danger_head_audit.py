"""danger 頭が **自分の学習目標をどれだけ当てられているか** を測る。

【なぜ 2026-08-29】
第八段でオラクル (真の危険度) を使うと平均順位が -0.28 まで改善したのに、
学習済みの danger 頭を使った pred20 は +0.0025 (判定不能) だった。
オラクルと頭は **同じ量** を指している (mjai_parser._oracle_labels の
danger = waits x (立直なら 1.0 / それ以外 0.6)、評価側の _true_danger34 も同じ)。
つまり信号は存在するのに、頭がそれを取れていない可能性が高い。

【疑っていること】supervised_trainer で
  - loss_waits  は pos_weight=20 付き (正例率 0.76% と分かっていたので入れた)
  - loss_danger は **重み無しの BCE**
であり、指標にも waits_f1 はあるが danger は 1 つも無い。
正例率が低い目標に重み無し BCE を掛けると「常にほぼ 0」と答えるのが最適解になる。
実測でも danger の出力は 中央値 0.0012 / 平均 0.0180 と潰れていた。

【何を出すか】
  - danger と waits の AUC を **同じサンプル** で比べる。
    waits >> danger なら原因は pos_weight の付け忘れで、学習し直せば取れる。
    どちらも低いなら、この特徴自体が現状の表現からは予測できない。
  - 評価が実際に使う「3 家を足した 34 次元」の形でも測る。
  - 較正 (予測の平均 vs 実際の平均) も出す。潰れ方の大きさが分かる。
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """順位和による AUC。label は 0/1。"""
    pos = label > 0
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # 同点は平均順位に均す (潰れた予測では同点が大量に出るので必須)
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v3/val_dataset.h5")
    ap.add_argument("--n", type=int, default=20000, help="使うサンプル数")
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
    print(f"デバイス: {device}")

    ds = MahjongSupervisedDataset(cli.data, is_train=False)
    n = min(cli.n, len(ds))
    # 先頭から連続で取ると同じ half-game に偏るので等間隔に間引く
    idxs = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    print(f"{cli.data}: 全 {len(ds):,} から {n:,} 件を等間隔で使う")

    d_pred, d_true, w_pred, w_true, t_pred, t_true = [], [], [], [], [], []
    dec_types = []
    with torch.no_grad():
        for s in range(0, n, cli.batch):
            batch = [ds[int(i)] for i in idxs[s:s + cli.batch]]
            st = torch.stack([b["state_2d"] for b in batch]).to(device)
            cv = torch.stack([b["cond_vec"] for b in batch]).to(device)
            sq = torch.stack([b["seq_hist"] for b in batch]).to(device)
            _, _, tp, dg, wt = model(st, cv, sq, rl_mode=False)
            d_pred.append(torch.sigmoid(dg.float()).cpu().numpy())
            w_pred.append(torch.sigmoid(wt.float()).cpu().numpy())
            t_pred.append(torch.sigmoid(tp.float()).cpu().numpy())
            d_true.append(torch.stack([b["target_danger"] for b in batch]).numpy())
            w_true.append(torch.stack([b["target_waits"] for b in batch]).numpy())
            t_true.append(torch.stack([b["target_tenpai"] for b in batch]).numpy())
            dec_types.append(np.array([int(b["decision_type"]) for b in batch]))
            if s % (cli.batch * 20) == 0:
                print(f"  {s:,}/{n:,}", flush=True)

    d_pred = np.concatenate(d_pred); d_true = np.concatenate(d_true)
    w_pred = np.concatenate(w_pred); w_true = np.concatenate(w_true)
    t_pred = np.concatenate(t_pred); t_true = np.concatenate(t_true)
    dec = np.concatenate(dec_types)

    print()
    print("=" * 62)
    print("【1】102 次元 (3 家 x 34 牌) そのままで")
    print("=" * 62)
    for name, p, y in (("danger", d_pred, d_true), ("waits", w_pred, w_true)):
        f = p.reshape(-1); t = y.reshape(-1)
        rate = float((t > 0).mean())
        print(f"  {name:7s}  正例率 {rate*100:6.3f}%   AUC {auc(f, t):.4f}   "
              f"予測平均 {f.mean():.4f} / 実際平均 {t.mean():.4f}   "
              f"予測中央値 {np.median(f):.4f}")
    tf = t_pred.reshape(-1); tt = t_true.reshape(-1)
    print(f"  {'tenpai':7s}  正例率 {(tt>0).mean()*100:6.3f}%   AUC {auc(tf, tt):.4f}   "
          f"予測平均 {tf.mean():.4f} / 実際平均 {tt.mean():.4f}")

    print()
    print("=" * 62)
    print("【2】3 家を足した 34 次元 (評価が実際に使う形)")
    print("=" * 62)
    d34p = d_pred.reshape(-1, 3, 34).sum(1).reshape(-1)
    d34t = d_true.reshape(-1, 3, 34).sum(1).reshape(-1)
    w34p = w_pred.reshape(-1, 3, 34).sum(1).reshape(-1)
    print(f"  danger  AUC {auc(d34p, d34t):.4f}   "
          f"予測平均 {d34p.mean():.4f} / 実際平均 {d34t.mean():.4f}")
    print(f"  waits   AUC {auc(w34p, d34t):.4f}   "
          f"予測平均 {w34p.mean():.4f}   (waits 頭で danger を代用したら)")

    print()
    print("=" * 62)
    print("【3】打牌の局面だけに絞って (罰が効くのはここだけ)")
    print("=" * 62)
    cnt = np.bincount(dec, minlength=8)
    print(f"  decision_type の内訳: {dict(enumerate(cnt.tolist()))}")
    for dt in np.unique(dec):
        m = dec == dt
        if m.sum() < 200:
            continue
        a = d_pred[m].reshape(-1, 3, 34).sum(1).reshape(-1)
        b = d_true[m].reshape(-1, 3, 34).sum(1).reshape(-1)
        c = w_pred[m].reshape(-1, 3, 34).sum(1).reshape(-1)
        print(f"  type {dt}  n={int(m.sum()):6,}  "
              f"danger AUC {auc(a, b):.4f}   waits AUC {auc(c, b):.4f}")

    print()
    print("=" * 62)
    print("【4】危険な局面に絞る (誰か 1 人でも聴牌している所)")
    print("=" * 62)
    any_tenpai = (t_true > 0).any(axis=1)
    m = any_tenpai
    print(f"  聴牌者が居る割合 {m.mean()*100:.1f}%  (n={int(m.sum()):,})")
    if m.sum() > 200:
        a = d_pred[m].reshape(-1, 3, 34).sum(1).reshape(-1)
        b = d_true[m].reshape(-1, 3, 34).sum(1).reshape(-1)
        c = w_pred[m].reshape(-1, 3, 34).sum(1).reshape(-1)
        print(f"  danger AUC {auc(a, b):.4f}   waits AUC {auc(c, b):.4f}")
        print(f"  この局面での予測平均 {a.mean():.4f} / 実際平均 {b.mean():.4f}")


if __name__ == "__main__":
    main()
