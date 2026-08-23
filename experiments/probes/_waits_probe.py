"""待ち予測ヘッド (aux_waits) の診断。訓練はしない、測るだけ。

背景: waits_f1 = 0.159 に対し tenpai_acc = 0.935。SL 側で最大の能力欠落に見える。
しかし F1 は **閾値 0.5 固定** で計算されており、target_waits の正例率は
約 0.8% (supervised_trainer.py の冒頭注記) で pos_weight も入っている。
この組み合わせでは 0.5 が最適閾値である可能性はほぼ無い ——
**0.159 の大半が閾値の選択ミスで、モデルの能力ではない** かもしれない。

そこを切り分けないまま学習し直すのは賭けなので、先に次を測る:

  1. 実際の正例率 (102 次元のうちどれだけが 1 か)
  2. 閾値を掃いたときの最良 F1 と、その閾値
  3. 閾値に依存しない指標 (AP = PR 曲線下面積)
  4. 「その家が聴牌している」条件付きでの性能
     —— 102 次元の大半は相手が聴牌していないので構造的に 0。
        非聴牌の家を当てるのは tenpai ヘッドの仕事であって waits の仕事ではない。
  5. ランダム推測との比較 (0.8% の正例率だと F1 のベースラインは極めて低い)
"""


from __future__ import annotations

# experiments/probes/ から実行しても親のモジュール (models, mahjong_env ...) を
# 読めるようにする。python は「スクリプトのあるディレクトリ」を sys.path に入れる
# ので、リポジトリ直下を明示的に足す必要がある。
import pathlib as _pl
import sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))

import argparse
import os

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "4")

import h5py  # noqa: E402
import torch  # noqa: E402

from models import SmartMahjongMultiTaskNet  # noqa: E402
from state_codec import unpack_state  # noqa: E402

SL_PATH = "sl_baseline_frozen.pth"


def load_model(device):
    sd = torch.load(SL_PATH, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict", "policy"):
            if k in sd:
                sd = sd[k]
                break
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(device)
    net.load_state_dict(sd)
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="評価するサンプル数")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--data", default="data_v3/val_dataset.h5")
    cli = ap.parse_args()

    device = torch.device("cpu")
    net = load_model(device)

    f = h5py.File(cli.data, "r")
    total = len(f["target_waits"])
    # 先頭に偏らないよう等間隔で抜く (局内の相関を避ける)
    idx = np.linspace(0, total - 1, cli.n, dtype=np.int64)

    logits_all, y_all, tenpai_all = [], [], []
    for s in range(0, len(idx), cli.batch):
        b = np.sort(idx[s:s + cli.batch])
        # データセットは圧縮形 (state_bin/ctx/dec) で持っているので、
        # supervised_trainer と同じ unpack_state で 256ch に戻す。
        s2d = torch.tensor(
            np.stack([unpack_state(f["state_bin"][i], f["state_ctx"][i], f["state_dec"][i])
                      for i in b]),
            dtype=torch.float32, device=device)
        cv = torch.tensor(f["cond_vec"][b], dtype=torch.float32, device=device)
        sq = torch.tensor(f["seq_hist"][b], dtype=torch.int64, device=device)
        with torch.no_grad():
            _, _, aux_t, _, aux_w = net(s2d, cv, sq, rl_mode=False)
        logits_all.append(aux_w.float().numpy())
        y_all.append(f["target_waits"][b].astype(np.float32))
        tenpai_all.append(aux_t.float().numpy())
        if (s // cli.batch) % 20 == 0:
            print(f"  {s}/{len(idx)}", flush=True)

    logit = np.concatenate(logits_all)          # (N, 102)
    y = np.concatenate(y_all)                   # (N, 102)
    prob = 1.0 / (1.0 + np.exp(-logit))
    f.close()

    N = len(y)
    pos_rate = y.mean()
    print("\n" + "=" * 64)
    print(f"サンプル {N}   次元 102 (= 3 家 x 34 牌)")
    print(f"正例率 = {pos_rate:.4%}   1 サンプルあたり平均 {y.sum(1).mean():.3f} 個の正例")
    print(f"正例が 1 つも無いサンプル: {(y.sum(1) == 0).mean():.1%}")

    def f1_at(th):
        p = prob > th
        tp = float((p & (y == 1)).sum())
        pp = float(p.sum())
        tt = float((y == 1).sum())
        if pp == 0 or tt == 0:
            return 0.0, 0.0, 0.0
        prec, rec = tp / pp, tp / tt
        return (2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0), prec, rec

    print("\n--- 閾値を掃く ---")
    best = (0.0, 0.5, 0, 0)
    for th in np.concatenate([np.arange(0.02, 0.5, 0.02), np.arange(0.5, 0.96, 0.05)]):
        fs, pr, rc = f1_at(th)
        if fs > best[0]:
            best = (fs, th, pr, rc)
    f05, p05, r05 = f1_at(0.5)
    print(f"  閾値 0.50 (訓練時の指標): F1 = {f05:.4f}  (適合率 {p05:.3f} / 再現率 {r05:.3f})")
    print(f"  最良の閾値 {best[1]:.2f}      : F1 = {best[0]:.4f}  (適合率 {best[2]:.3f} / 再現率 {best[3]:.3f})")

    # 閾値に依存しない指標 (average precision)
    order = np.argsort(-prob.ravel())
    yl = y.ravel()[order]
    tp_cum = np.cumsum(yl)
    prec = tp_cum / np.arange(1, len(yl) + 1)
    ap = float((prec * yl).sum() / max(1.0, yl.sum()))
    print(f"\n  AP (PR 曲線下面積, 閾値非依存) = {ap:.4f}")
    print(f"  ランダム予測の AP = 正例率 = {pos_rate:.4f}   -> {ap/pos_rate:.1f} 倍")

    # 聴牌している家に限った性能。非聴牌の家は構造的に全 0 なので、
    # そこを当てるのは tenpai ヘッドの仕事であって waits の仕事ではない。
    seat_has = y.reshape(N, 3, 34).sum(2) > 0          # (N,3) その家が待ちを持つ
    pw = prob.reshape(N, 3, 34)
    yw = y.reshape(N, 3, 34)
    if seat_has.sum() > 0:
        pc, yc = pw[seat_has], yw[seat_has]            # (M, 34)
        print(f"\n--- 聴牌している家のみ ({seat_has.sum()} 件, 全体の {seat_has.mean():.1%}) ---")
        print(f"  その条件での正例率 = {yc.mean():.2%} (34 牌中 平均 {yc.sum(1).mean():.2f} 種)")
        k = int(round(yc.sum(1).mean()))
        topk = np.argsort(-pc, axis=1)[:, :max(1, k)]
        hit = np.take_along_axis(yc, topk, axis=1).sum(1)
        print(f"  上位 {max(1,k)} 牌を答えたときの再現率 = {(hit / yc.sum(1)).mean():.3f}")
        top1 = np.argsort(-pc, axis=1)[:, :1]
        h1 = np.take_along_axis(yc, top1, axis=1).sum(1)
        print(f"  第 1 候補が実際の待ちである率  = {h1.mean():.3f}  (ランダムなら {yc.mean():.3f})")
    # ---- 集約した放銃リスクの順位付け ----
    # danger ラベルは waits * (立直 1.0 / 非立直 0.6) という定数倍なので独立情報ではない。
    # 実戦で効くのは「この牌を切ったら誰かに当たるか」= 3 家の集約:
    #     P(放銃 | 牌 t) = 1 - Π_i (1 - p_i(t))
    # 102 次元を 34 次元に畳んだこの量こそ打牌判断が依存する対象で、
    # 逐家逐牌の F1 とは別物。ここまで一度も測られていなかった。
    agg_p = 1.0 - np.prod(1.0 - pw, axis=1)        # (N, 34)
    agg_y = (yw.sum(1) > 0).astype(np.float32)     # (N, 34) 誰かの待ちなら 1

    has = agg_y.sum(1) > 0
    ap_, ay_ = agg_p[has], agg_y[has]
    print()
    print(f"--- 集約した放銃リスク ({int(has.sum())} 件 = 誰かが聴牌している局面) ---")
    print(f"  危険牌の割合 = {ay_.mean():.2%} (34 種中 平均 {ay_.sum(1).mean():.2f} 種)")

    # 順位付けの質: 最も安全と判断した牌が実際に安全だった率
    safest = np.argmin(ap_, axis=1)
    hit_safe = 1.0 - np.take_along_axis(ay_, safest[:, None], axis=1).ravel()
    print(f"  最安全と判断した牌が実際に安全だった率 = {hit_safe.mean():.3f} "
          f"(ランダムなら {1 - ay_.mean():.3f})")

    # 最も危険と判断した牌が実際に危険だった率
    most = np.argmax(ap_, axis=1)
    hit_dan = np.take_along_axis(ay_, most[:, None], axis=1).ravel()
    print(f"  最危険と判断した牌が実際に危険だった率 = {hit_dan.mean():.3f} "
          f"(ランダムなら {ay_.mean():.3f})")

    # AUC: 危険牌が安全牌より高く順位付けされる確率
    n_auc = 0; n_ok = 0.0
    for i in range(len(ap_)):
        d = ap_[i][ay_[i] == 1]; sfe = ap_[i][ay_[i] == 0]
        if len(d) and len(sfe):
            n_ok += float((d[:, None] > sfe[None, :]).mean()); n_auc += 1
    if n_auc:
        print(f"  局面内 AUC (危険牌を安全牌より上に置く率) = {n_ok/n_auc:.3f}  (ランダム 0.500)")
    print("=" * 64)


if __name__ == "__main__":
    main()
