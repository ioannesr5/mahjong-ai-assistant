"""rollout_engine の健全性確認。再生が元の局面を復元するか、足並み展開が動くか。"""
from __future__ import annotations
import sys, time, hashlib
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch
from models import SmartMahjongMultiTaskNet
from rl_ppo_trainer import load_policy_state
from rollout_engine import BranchableEnv, rollout_lockstep

def h(sd):
    m = hashlib.md5()
    for k in ("state_2d", "cond_vec", "seq_hist"):
        m.update(np.ascontiguousarray(sd[k]).tobytes())
    return m.hexdigest()[:12]

def main():
    torch.set_num_threads(2)          # 評価が 16 プロセス走っているので控えめに
    dev = torch.device("cpu")
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(dev)
    net.load_state_dict(load_policy_state("sl_baseline_frozen.pth")[1]); net.eval()

    SEED = 999001
    env = BranchableEnv()
    sd, mask, cp = env.reset_hanchan(seed=SEED)
    spec = dict(seed_base=SEED, scores=[int(x) for x in env.scores], oya=env.oya,
                bakaze=env.bakaze, kyoku=env.kyoku, honba=env.honba,
                kyotaku=env.kyotaku, kyoku_count=env.kyoku_count)
    acts = []
    # 40 手進めて、そこを分岐点にする
    with torch.no_grad():
        for _ in range(40):
            s2d = torch.from_numpy(sd["state_2d"]).unsqueeze(0)
            cv = torch.from_numpy(sd["cond_vec"]).unsqueeze(0)
            sq = torch.from_numpy(sd["seq_hist"]).unsqueeze(0)
            p, *_ = net(s2d, cv, sq, True)
            a = int(torch.argmax(p.float() + (1.0 - torch.from_numpy(mask).unsqueeze(0)) * -1e9))
            acts.append(a)
            sd, mask, _r, _d, cp, info = env.step(a)
            if info["hand_done"]:
                print("40 手以内に局が終わった。分岐点を早める必要あり。"); return
    print(f"分岐点: {len(acts)} 手目  現在手番 p{cp}  合法手 {int(mask.sum())} 通り")
    orig = h(sd)

    # --- 1. 再生が元の局面を復元するか ---
    b = BranchableEnv(); b.start_kyoku(spec); b.replay(acts)
    bsd, bmask, bcp = b.snapshot()
    print(f"\n1. 再生の再現性   元 {orig}  再生 {h(bsd)}  "
          f"{'一致' if h(bsd)==orig else '★不一致'}   手番 {bcp} ({'一致' if bcp==cp else '★不一致'})")

    # --- 2. reshuffle が未来だけを変えるか ---
    b2 = BranchableEnv(); b2.start_kyoku(spec); b2.replay(acts); b2.reshuffle_future(4242)
    r2sd, _, _ = b2.snapshot()
    print(f"2. reshuffle 後   {h(r2sd)}  "
          f"{'観測は不変 (正しい)' if h(r2sd)==orig else '★観測が変わった'}")

    # --- 3. 足並み展開 ---
    for K in (8, 40, 80):
        envs = []
        for i in range(K):
            e = BranchableEnv(); e.start_kyoku(spec); e.replay(acts); e.reshuffle_future(1000+i)
            envs.append(e)
        t0 = time.perf_counter()
        pay, left = rollout_lockstep(envs, net, dev)
        dt = time.perf_counter() - t0
        pay = np.array(pay)
        print(f"3. 展開 K={K:<3d}  {dt:6.2f}s  ({dt/K*1000:6.1f} ms/本)  "
              f"未完 {left}  p0 局収支 平均 {pay.mean():+8.1f}  sd {pay.std():7.1f}  "
              f"範囲 [{pay.min():+.0f}, {pay.max():+.0f}]")

if __name__ == "__main__":
    main()
