"""AWR (advantage-weighted regression) が成り立つかの前提検証。

AWR は  損失 = -log pi(a|s) * exp(A(s,a)/beta)  で、優位性 A = R - V(s) を重みにする。
効くためには **A に「その 1 手」に帰属する信号** が入っていないといけない。

ところが:
  - R に終局順位点を使うと、同じ半荘の全決定が同じ R をもらう
    -> 局内で重みが一切区別されない (「この半荘が良かったか」しか言えない)
  - R に局収支を使っても、同じ局の全決定が同じ R をもらう

なので「本当に 1 手に帰属する信号があるか」を先に測る。
判定材料はデータ内にある: target_waits があるので
**打った牌が他家の待ちに刺さっていたか** が分かる。
優位性が有効な信号なら、刺さった手は系統的に A が負になるはず。

測るもの:
  1. V(s) が自分の目標 (0.5*局収支 + 0.5*順位点) をどれだけ説明できるか
  2. 「待ちに刺さった打牌」と「刺さらなかった打牌」で A の平均が分かれるか
     -> これが分かれなければ、A は 1 手の良し悪しを見ていない = AWR は効かない
  3. その差の効果量 (Cohen's d) と、exp(A/beta) 重みの実際のばらつき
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

import actions as A  # noqa: E402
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
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--beta", type=float, default=0.5)
    cli = ap.parse_args()

    device = torch.device("cpu")
    net = load_model(device)
    f = h5py.File(cli.data, "r")
    total = len(f["target_action"])
    idx = np.linspace(0, total - 1, cli.n, dtype=np.int64)

    Vp, R, act, dtyp, waits = [], [], [], [], []
    for s in range(0, len(idx), cli.batch):
        b = np.sort(idx[s:s + cli.batch])
        s2d = torch.tensor(
            np.stack([unpack_state(f["state_bin"][i], f["state_ctx"][i], f["state_dec"][i])
                      for i in b]), dtype=torch.float32, device=device)
        cv = torch.tensor(f["cond_vec"][b], dtype=torch.float32, device=device)
        sq = torch.tensor(f["seq_hist"][b], dtype=torch.int64, device=device)
        with torch.no_grad():
            _, v, _, _, _ = net(s2d, cv, sq, rl_mode=False)
        Vp.append(v.squeeze(-1).float().numpy())
        # SL の value 目標と同じ配合 (supervised_trainer: final_value_weight=0.5)
        R.append(0.5 * f["target_score"][b] + 0.5 * f["target_score_final"][b])
        act.append(f["target_action"][b])
        dtyp.append(f["decision_type"][b])
        waits.append(f["target_waits"][b])
        if (s // cli.batch) % 20 == 0:
            print(f"  {s}/{len(idx)}", flush=True)
    f.close()

    Vp = np.concatenate(Vp); R = np.concatenate(R).astype(np.float64)
    act = np.concatenate(act); dtyp = np.concatenate(dtyp)
    waits = np.concatenate(waits).reshape(-1, 3, 34)
    Adv = R - Vp

    print("\n" + "=" * 66)
    ev = 1.0 - np.var(R - Vp) / np.var(R)
    print(f"1. V(s) の自目標に対する説明力")
    print(f"   R (0.5*局収支+0.5*順位点): 平均 {R.mean():+.4f}  sd {R.std():.4f}")
    print(f"   V(s):                      平均 {Vp.mean():+.4f}  sd {Vp.std():.4f}")
    print(f"   explained_var = {ev:+.4f}   (0 ならゼロ予測と同等)")
    print(f"   優位性 A = R - V:          平均 {Adv.mean():+.4f}  sd {Adv.std():.4f}")

    # --- 打牌が他家の待ちに刺さっていたか ---
    is_discard = dtyp == 0
    dis_act = act[is_discard]
    # 打牌アクション 0..33 が牌種に対応する
    ok = (dis_act >= 0) & (dis_act < 34)
    ai = dis_act[ok].astype(np.int64)
    w = waits[is_discard][ok]                       # (M,3,34)
    hit = w[np.arange(len(ai)), :, ai].sum(1) > 0   # 誰かの待ちに一致
    a_dis = Adv[is_discard][ok]

    print(f"\n2. 打牌 {len(ai)} 件のうち、他家の待ちに刺さった手: "
          f"{hit.sum()} ({hit.mean():.2%})")
    if hit.sum() > 10 and (~hit).sum() > 10:
        m1, m0 = a_dis[hit].mean(), a_dis[~hit].mean()
        s1, s0 = a_dis[hit].std(), a_dis[~hit].std()
        pooled = np.sqrt(((len(a_dis[hit]) - 1) * s1**2 + ((~hit).sum() - 1) * s0**2)
                         / (len(a_dis) - 2))
        d = (m1 - m0) / pooled
        se = pooled * np.sqrt(1 / hit.sum() + 1 / (~hit).sum())
        z = (m1 - m0) / se
        print(f"   刺さった手  : A 平均 {m1:+.4f} (sd {s1:.3f})")
        print(f"   刺さらぬ手  : A 平均 {m0:+.4f} (sd {s0:.3f})")
        print(f"   差 = {m1-m0:+.4f}   z = {z:+.2f}   効果量 Cohen's d = {d:+.3f}")
        if abs(d) < 0.1:
            print("   -> 効果量が極小。A は 1 手の良し悪しをほとんど見ていない。")
        elif abs(d) < 0.3:
            print("   -> 小さいが有意な信号あり。AWR は効くかもしれないが弱い。")
        else:
            print("   -> 明確な信号あり。AWR に投資する価値がある。")

    # --- AWR の重みが実際にどれだけばらつくか ---
    print(f"\n3. AWR の重み exp(A/beta), beta={cli.beta}")
    wgt = np.exp(np.clip(Adv / cli.beta, -10, 10))
    wgt = wgt / wgt.mean()
    print(f"   重み: 中央値 {np.median(wgt):.3f}  5% {np.percentile(wgt,5):.3f}  "
          f"95% {np.percentile(wgt,95):.3f}  最大 {wgt.max():.1f}")
    eff = wgt.sum() ** 2 / (wgt ** 2).sum()
    print(f"   実効サンプル数 = {eff:.0f} / {len(wgt)} ({eff/len(wgt):.1%})")
    print("   (実効サンプル数が大きく減るなら、重み付けで大半のデータを捨てている)")
    print("=" * 66)


if __name__ == "__main__":
    main()
