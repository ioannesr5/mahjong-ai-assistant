"""オラクル critic の可行性検証。

問い: explained_var が 0.3 で頭打ちなのは「モデルの能力不足」なのか、
それとも「公開情報だけでは原理的に予測できない」のか。

麻雀は不完全情報ゲームで、V(s) が見ているのは p0 の公開観測 (93ch) だけ。
一局の結果は他家の暗牌と山の残りに左右されるので、見えない情報で結果を
予測しようとしている以上、どんなに大きな網でも上限がある —— これが本当なら
「価値頭を単独訓練すると過学習して逆に下がる (+0.272 -> +0.099)」という
実測とも辻褄が合う (見えないものを当てようとして牌運を丸暗記している)。

やること: 凍結 SL 基線でロールアウトし、p0 の各決定点で
    hidden      … 1024 次元。models.py の value_head が実際に読んでいる表現そのもの
    oracle obs  … 18ch x 34 = 612 次元。他家の手牌など隠れ情報
    回報        … その局の GRP 報酬 (gamma=1 なので局内の全ステップに同じ値)
を集め、**オフラインで** 2 つの回帰を訓練して held-out の explained_var を比べる。

    公開のみ         : hidden -> 回報
    公開 + オラクル  : [hidden, oracle] -> 回報

上がらなければ情報の問題ではなく麻雀そのものの偶然性なので、
非対称 critic (Suphx の "oracle guiding") は諦めるべき。
上がるなら、そこが十二組の単変数対照で破れなかった 0.3 の壁の正体。

学習コードには一切触らない。失敗しても 30 分。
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
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402

from mahjong_env import MultiAgentMahjongEnvWrapper  # noqa: E402
from models import SmartMahjongMultiTaskNet, directml_safe_masked_sample  # noqa: E402
from placement_model import GRP_WEIGHTS_PATH, GRPEvaluator  # noqa: E402
from reward import RewardConfig, grp_hand_reward  # noqa: E402

SL_PATH = "sl_baseline_frozen.pth"


def load_policy(path, device):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict", "policy"):
            if k in sd:
                sd = sd[k]
                break
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(device)
    net.load_state_dict(sd)
    net.eval()
    return net


def collect(n_steps, device):
    net = load_policy(SL_PATH, device)
    grp = GRPEvaluator(GRP_WEIGHTS_PATH)
    rcfg = RewardConfig()
    env = MultiAgentMahjongEnvWrapper()

    # value_head が読む 1024 次元をそのまま取り出す
    box = {}
    net.fusion_fc.register_forward_hook(lambda m, i, o: box.__setitem__("h", o.detach()))

    H, O, Vp = [], [], []          # hidden / oracle / モデル自身の V(s)
    pend_idx = []                  # 現在の局に属するサンプルの添字
    Y = []                         # 回報 (局が終わってから埋める)

    state_dict, mask, cur = env.reset_hanchan()
    t0 = time.time()
    while len(Y) < n_steps:
        s2d = torch.tensor(state_dict["state_2d"], dtype=torch.float32, device=device).unsqueeze(0)
        cv = torch.tensor(state_dict["cond_vec"], dtype=torch.float32, device=device).unsqueeze(0)
        sq = torch.tensor(state_dict["seq_hist"], dtype=torch.int64, device=device).unsqueeze(0)
        tm = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            p_out, v_head, _, _, _ = net(s2d, cv, sq, rl_mode=True)
            a = int(directml_safe_masked_sample(p_out, tm)[0].item())

        if cur == 0:
            H.append(box["h"][0].float().cpu().numpy())
            # オラクル観測は「今この瞬間」の隠れ情報。行動の前に取る。
            O.append(np.asarray(env.env.get_oracle_obs(0), dtype=np.float32).ravel())
            Vp.append(float(v_head[0, 0]))
            pend_idx.append(len(Y))
            Y.append(np.nan)        # 局が終わったら埋める

        state_dict, mask, _r, done, cur, info = env.step(a)

        if info.get("hand_done"):
            g = grp_hand_reward(grp, rcfg, info, seat=0)
            for i in pend_idx:
                Y[i] = g            # gamma=1 なので局内は同じ回報
            pend_idx = []
            if len(Y) % 2000 < 20:
                el = time.time() - t0
                print(f"  {len(Y)}/{n_steps} ステップ ({el:.0f}s)", flush=True)

        if done:
            state_dict, mask, cur = env.reset_hanchan()
            pend_idx = []           # 未確定のぶんは捨てる

    n = len(Y)
    keep = [i for i in range(n) if not np.isnan(Y[i])]
    return (np.array([H[i] for i in keep]), np.array([O[i] for i in keep]),
            np.array([Vp[i] for i in keep]), np.array([Y[i] for i in keep]))


def ridge_ev(Xtr, ytr, Xte, yte, lam):
    """閉形式のリッジ回帰。held-out の explained variance を返す。"""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1), dtype=np.float32)])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1), dtype=np.float32)])
    d = Xtr.shape[1]
    A = Xtr.T @ Xtr + lam * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(A, Xtr.T @ ytr)
    pred = Xte @ w
    return 1.0 - np.var(yte - pred) / np.var(yte), pred


def best_ridge(Xtr, ytr, Xte, yte, name):
    best = (-9e9, None, None)
    for lam in (1e1, 1e2, 1e3, 1e4, 1e5):
        ev, _ = ridge_ev(Xtr, ytr, Xte, yte, lam)
        if ev > best[0]:
            best = (ev, lam, None)
    print(f"  {name:26s} explained_var = {best[0]:+.4f}   (lambda={best[1]:g})")
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12000)
    cli = ap.parse_args()

    device = torch.device("cpu")
    print(f"収集開始: 目標 {cli.steps} ステップ (p0 の決定点のみ)")
    H, O, Vp, Y = collect(cli.steps, device)
    print(f"\n収集完了: {len(Y)} サンプル   hidden={H.shape[1]}次元  oracle={O.shape[1]}次元")
    print(f"回報 Y: 平均={Y.mean():+.4f}  標準偏差={Y.std():.4f}")

    cut = int(len(Y) * 0.7)
    tr, te = slice(0, cut), slice(cut, None)
    ytr, yte = Y[tr], Y[te]

    print(f"\n訓練 {cut} / 検証 {len(Y)-cut} (時系列で分割、シャッフルしない)\n")

    # 0) モデル自身の V(s) がそのまま持っている説明力
    ev_v = 1.0 - np.var(yte - Vp[te]) / np.var(yte)
    print(f"  {'SL の value_head そのまま':26s} explained_var = {ev_v:+.4f}")

    ev_pub = best_ridge(H[tr], ytr, H[te], yte, "公開のみ (hidden 1024)")
    ev_orc = best_ridge(O[tr], ytr, O[te], yte, "オラクルのみ (612)")
    both_tr = np.hstack([H[tr], O[tr]])
    both_te = np.hstack([H[te], O[te]])
    ev_both = best_ridge(both_tr, ytr, both_te, yte, "公開 + オラクル")

    print("\n" + "=" * 62)
    print(f"公開のみ {ev_pub:+.4f}  ->  公開+オラクル {ev_both:+.4f}   "
          f"増分 {ev_both - ev_pub:+.4f}")
    if ev_both > ev_pub + 0.10:
        print("=> 情報のボトルネックを確認。非対称 critic に投資する価値あり。")
    elif ev_both > ev_pub + 0.03:
        print("=> 効果はあるが小さい。実装コストと見合うか要検討。")
    else:
        print("=> オラクルを足しても伸びない。情報の問題ではなく麻雀そのものの偶然性。")
        print("   非対称 critic は諦めるべき。")
    print("=" * 62)


if __name__ == "__main__":
    main()
