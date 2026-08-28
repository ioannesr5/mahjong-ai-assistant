"""展開探索の天井を測る。**機械を作る前に、作る価値があるかを測る。**

【問い】完全情報 (他家の手牌が見えている) で展開しても、候補となる打牌を
区別できるのか。区別できないなら、確定化を実装しても意味がない。

【なぜ天井なのか】`reshuffle_yama` は四家の手牌をそのままに未見の牌山だけ
切り直す。つまりこの道具で作れる展開は他家の手牌を知っている。
打ち手としては反則だが、**上界としては正しい**。上界が小さければ下界は語るまでもない。

【測るもの】1 局収支の sd は約 9,700 点ある (実測)。候補どうしの差は
おそらく数百点なので、独立に展開したのでは K=1,000 本積んでも足りない。
だが候補すべてに **同じ未来の牌山** を割り当てれば対応がつく。
今日の午前、対局評価で同じことをして SE を 0.0456 -> 0.0392 に下げた。
そこでの利得は 14% しかなかったが、ここでは打牌 1 手ぶんしか違わない枝を
比べるので、相殺はもっと強く効くはず。

  独立の sd    -> 天井の測定に必要な展開数
  対応差の sd  -> **こちらが実際に必要な数**

この 2 つの比が、探索が実験として成立するかどうかを決める。
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from models import SmartMahjongMultiTaskNet
from rl_ppo_trainer import load_policy_state
from rollout_engine import BranchableEnv, rollout_lockstep
import actions as A


def spec_of(env) -> dict:
    return dict(seed_base=env._seed_base, scores=[int(x) for x in env.scores],
                oya=env.oya, bakaze=env.bakaze, kyoku=env.kyoku, honba=env.honba,
                kyotaku=env.kyotaku, kyoku_count=env.kyoku_count)


@torch.no_grad()
def greedy(net, sd, mask):
    s2d = torch.from_numpy(sd["state_2d"]).unsqueeze(0)
    cv = torch.from_numpy(sd["cond_vec"]).unsqueeze(0)
    sq = torch.from_numpy(sd["seq_hist"]).unsqueeze(0)
    p, *_ = net(s2d, cv, sq, True)
    logits = p.float()[0] + (1.0 - torch.from_numpy(mask)) * -1e9
    return int(torch.argmax(logits)), logits


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=6, help="調べる決定点の数")
    ap.add_argument("--candidates", type=int, default=4, help="上位いくつの打牌を比べるか")
    ap.add_argument("--rollouts", type=int, default=40, help="候補 1 つあたりの展開数")
    ap.add_argument("--seed", type=int, default=999001)
    ap.add_argument("--threads", type=int, default=2)
    cli = ap.parse_args()

    torch.set_num_threads(cli.threads)
    dev = torch.device("cpu")
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(dev)
    net.load_state_dict(load_policy_state("sl_baseline_frozen.pth")[1])
    net.eval()

    indep_sds, paired_sds, gaps = [], [], []
    # 方策の第 1 候補が、展開の平均収支で何位に来るか。
    # 1 位ばかりなら方策は既に最適に近い。下位ばかりなら伸び代がある。
    policy_ranks = []
    t_start = time.perf_counter()
    found = 0
    hanchan = 0

    while found < cli.points:
        hanchan += 1
        env = BranchableEnv()
        sd, mask, cp = env.reset_hanchan(seed=cli.seed + hanchan)
        spec, acts = spec_of(env), []
        # 局の半ばまで進める (序盤は選択の重みが小さい)
        for step_i in range(200):
            a, _ = greedy(net, sd, mask)
            # p0 の打牌決定で、候補が十分ある局面を分岐点にする
            legal_discards = [i for i in range(34) if mask[i] > 0]
            if (cp == 0 and len(legal_discards) >= cli.candidates
                    and 20 <= step_i <= 60 and found < cli.points):
                _, logits = greedy(net, sd, mask)
                order = sorted(legal_discards, key=lambda i: -float(logits[i]))
                cands = order[:cli.candidates]
                gap = float(logits[cands[0]] - logits[cands[-1]])

                M, K = len(cands), cli.rollouts
                envs, tag = [], []
                for ci, c in enumerate(cands):
                    for r in range(K):
                        e = BranchableEnv()
                        e.start_kyoku(spec)
                        e.replay(acts)
                        e.step(int(c))               # 候補の打牌
                        e.reshuffle_future(70000 + r)  # ★ 候補間で同じ r = 共通乱数
                        envs.append(e)
                        tag.append((ci, r))
                t0 = time.perf_counter()
                pay, left = rollout_lockstep(envs, net, dev)
                dt = time.perf_counter() - t0

                P = np.zeros((M, K))
                for (ci, r), v in zip(tag, pay):
                    P[ci, r] = v
                indep_sd = float(P.std(ddof=1))
                # 対応差: 1 位候補と他候補の、同じ r どうしの差
                dif = P[0:1, :] - P[1:, :]
                paired_sd = float(dif.std(ddof=1))
                indep_sds.append(indep_sd); paired_sds.append(paired_sd); gaps.append(gap)
                means = P.mean(1)
                pr = int(1 + (means > means[0]).sum())
                policy_ranks.append(pr)
                found += 1
                print(f"[{found}/{cli.points}] 半荘{hanchan} 手{step_i} 候補{M} 展開{K}  "
                      f"{dt:5.1f}s 未完{left}  logit差 {gap:5.2f}  "
                      f"平均収支 {np.array2string(P.mean(1), precision=0, floatmode='fixed')}  "
                      f"独立sd {indep_sd:7.0f}  対応差sd {paired_sd:7.0f}  方策の順位 {pr}/{M}")
                if found >= cli.points:
                    break
            acts.append(a)
            sd, mask, _r, _d, cp, info = env.step(a)
            if info["hand_done"]:
                break

    isd, psd = float(np.mean(indep_sds)), float(np.mean(paired_sds))
    print(f"\n=== まとめ ({time.perf_counter()-t_start:.0f}s) ===")
    print(f"  独立の sd     {isd:8.0f} 点")
    print(f"  対応差の sd   {psd:8.0f} 点     相殺率 {1-psd/max(isd,1e-9):.1%}")
    for target in (300, 500, 1000):
        n_i = (1.96 * isd / target) ** 2
        n_p = (1.96 * psd / target) ** 2
        print(f"  {target:>5} 点の差を 5% 水準で拾う: 独立 {n_i:9,.0f} 本 / 対応あり {n_p:9,.0f} 本")
    pr = np.array(policy_ranks)
    print("")
    print(f"  方策の第 1 候補の順位 (展開の平均収支で): 平均 {pr.mean():.2f} / {cli.candidates}"
          f"   偶然なら {(cli.candidates+1)/2:.2f}")
    print(f"    内訳 " + "  ".join(f"{k}位 {int((pr==k).sum())}" for k in range(1, cli.candidates+1)))


if __name__ == "__main__":
    main()
