"""評価の実時間のうち、**モデルの前向きが占める割合**を測る。

【なぜ要るか 2026-09-07】bench_eval_forward.py は前向きだけを見て
DirectML が 12.1 倍と出した。だがそれは天井であって、
評価の実時間には環境の駒進めと特徴量の組み立ても入る。
前向きが全体の半分しか占めていないなら、無限に速い GPU でも 2 倍にしかならない
(Amdahl)。**この割合を測らずに GPU 化を決めてはいけない。**

【測り方】評価の内側の環（rl_ppo_trainer.py 588-660 行）をそのまま写し、
**モデルの呼び出しだけを外す**。手は mask から最初の合法手を選ぶ。
残る時間が「前向き以外」の全部 —— 環境の駒進め、特徴量の tensor 化、
mask 適用、決着判定。

同時に **1 半荘あたりの決定回数** も数える。これが分かると
  前向きの時間 = 決定回数 / (1 スレッド batch=1 の局面毎秒)
として、実測の 1 半荘あたり時間と突き合わせられる。

【注意】手が変わるので牌の流れは本物の評価と同じにならない。
測っているのは「1 半荘あたりの決定回数と環境コストのおおよその水準」であって、
特定の対局の再現ではない。決定回数は打ち手にある程度依存する
(和了が早いと局が短い) ので、そこは誤差として扱う。
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from mahjong_env import MultiAgentMahjongEnvWrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hanchan", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--forward-rate", type=float, default=39.4,
                    help="1 スレッド batch=1 の局面毎秒 (bench_eval_forward.py の実測)")
    ap.add_argument("--now-per-worker", type=float, default=0.0448,
                    help="現行の 1 worker あたり半荘毎秒 (第十九段の実測 0.538/12)")
    args = ap.parse_args()

    torch.set_num_threads(1)          # worker と同条件
    device = torch.device("cpu")
    env = MultiAgentMahjongEnvWrapper()

    decisions = 0
    done_hanchan = 0
    state_dict, mask, current_player = env.reset_hanchan(seed=args.seed)

    t0 = time.perf_counter()
    while done_hanchan < args.hanchan:
        # --- 評価の内側の環と同じ tensor 化 (ここは前向き以外の費用) ---
        s_2d = torch.tensor(state_dict["state_2d"], dtype=torch.float32,
                            device=device).unsqueeze(0)
        c_vec = torch.tensor(state_dict["cond_vec"], dtype=torch.float32,
                             device=device).unsqueeze(0)
        seq_h = torch.tensor(state_dict["seq_hist"], dtype=torch.int64,
                             device=device).unsqueeze(0)
        t_mask = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

        # --- ここに本来はモデルの前向きが入る。それを外している ---
        # 合法手のうち最初のものを選ぶ。形は argmax(masked_logits) と同じ。
        masked = torch.zeros_like(t_mask) + (1.0 - t_mask) * -1e9
        action_val = int(torch.argmax(masked, dim=-1).item())
        decisions += 1

        next_state_dict, next_mask, _r, done, next_player, _info = env.step(action_val)
        if done:
            done_hanchan += 1
            next_state_dict, next_mask, next_player = env.reset_hanchan(
                seed=args.seed + done_hanchan)
        state_dict, mask, current_player = next_state_dict, next_mask, next_player
    dt = time.perf_counter() - t0

    per_h = decisions / args.hanchan
    env_s_per_h = dt / args.hanchan
    fwd_s_per_h = per_h / args.forward_rate
    now_s_per_h = 1.0 / args.now_per_worker

    print(f"半荘 {args.hanchan} / 決定 {decisions:,}")
    print()
    print(f"  1 半荘あたりの決定回数      {per_h:>9.1f} 回")
    print(f"  1 半荘あたり 前向き以外     {env_s_per_h:>9.2f} 秒   (実測)")
    print(f"  1 半荘あたり 前向き         {fwd_s_per_h:>9.2f} 秒   "
          f"(= {per_h:.0f} / {args.forward_rate} 局面毎秒)")
    print(f"  合計の見込み                {env_s_per_h + fwd_s_per_h:>9.2f} 秒")
    print(f"  現行の実測 (1 worker)       {now_s_per_h:>9.2f} 秒")
    print()
    share = fwd_s_per_h / max(1e-9, env_s_per_h + fwd_s_per_h)
    print(f"  **前向きが占める割合 {share*100:.1f}%**")
    print()
    print("  Amdahl: 前向きだけを k 倍にしたときの全体の短縮率")
    for k in (2, 4, 8, 12, 100):
        speed = 1.0 / ((1 - share) + share / k)
        print(f"    前向き {k:>4}x -> 全体 {speed:>5.2f}x")
    print()
    print("  ※ 手が変わるので牌の流れは本物と同じでない。決定回数は打ち手に")
    print("     ある程度依存する (和了が早ければ局が短い)。水準の測定であって")
    print("     特定の対局の再現ではない。")


if __name__ == "__main__":
    main()
