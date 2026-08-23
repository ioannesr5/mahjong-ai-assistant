"""同一牌山 (Common Random Numbers) の分散削減効果を測る最小検証。

狙い: PPO の advantage に混ざっている
    回報 = 牌運 (配牌・ツモ) + 判断の質
のうち、牌運がどれだけを占めるかを実測する。

同じ seed = 同じ牌山で K 本の軌跡を回し、回報の分散を

    総分散 = 牌山「間」分散 (= 牌運) + 牌山「内」分散 (= 判断 + 残差)

に分解する。牌山間が支配的なら、同一牌山の平均をベースラインに引くだけで
その成分が丸ごと消える —— 統計的に平均して消すのではなく、構造的に消える。

実測済みの背景: explained_var の上限は約 0.3。価値頭を単独訓練すると
逆に下がる (+0.272 -> +0.099)。つまり回報の予測可能な成分は元々 3 割しかなく、
残りが牌運という診断。この検証はその診断を直接の数字にする。

【注意】pymahjong の MahjongEnv.reset(seed=...) は壊れている。
中で self.t.seed = seed と代入しているが、下層の Table には seed 属性が無く
set_seed() メソッドしか無いので AttributeError になる。ここで当て直す。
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
import sys
import time
from collections import defaultdict

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pymahjong  # noqa: E402
import pymahjong as pm  # noqa: E402
import torch  # noqa: E402

import mahjong_env  # noqa: E402
from mahjong_env import MultiAgentMahjongEnvWrapper  # noqa: E402
from models import SmartMahjongMultiTaskNet  # noqa: E402
from placement_model import GRP_WEIGHTS_PATH, GRPEvaluator  # noqa: E402
from reward import RewardConfig, grp_hand_reward  # noqa: E402

SL_PATH = "sl_baseline_frozen.pth"
GRP_PATH = GRP_WEIGHTS_PATH


# --------------------------------------------------------------- seed patch
_PENDING_SEED: int | None = None


def _patched_reset(self, *, oya=None, game_wind=None, scores=None, seed=None,
                   kyoutaku=0, honba=0, debug_mode=None):
    """上流の reset を置き換え、set_seed() を正しく呼ぶ版。

    引数の意味は上流と同じ。seed は _PENDING_SEED からも取れるようにして、
    ラッパー (MultiAgentMahjongEnvWrapper) を書き換えずに牌山を固定できるようにする。
    """
    if scores is None:
        scores = [25000] * 4
    if oya is None:
        oya = self.game_count % 4
    if game_wind is None:
        game_wind = "east"

    self.t = pm.Table()
    use_seed = seed if seed is not None else _PENDING_SEED
    if use_seed is not None:
        self.t.set_seed(int(use_seed))
    if debug_mode is not None:
        self.t.set_debug_mode(debug_mode)

    self.t.game_init_with_config(
        [], [int(s) for s in scores], int(kyoutaku), int(honba),
        ["east", "south", "west", "north"].index(game_wind), int(oya),
    )
    self.riichi_stage2 = False
    self.may_riichi_tile_id = None
    self.game_count += 1
    self._proceed()


def install_seed_patch():
    pymahjong.MahjongEnv.reset = _patched_reset
    mahjong_env.pymahjong.MahjongEnv.reset = _patched_reset


# --------------------------------------------------------------------- model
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


def sample_action(net, state_dict, mask, device, rng, greedy=False):
    s2d = torch.tensor(state_dict["state_2d"], dtype=torch.float32, device=device).unsqueeze(0)
    cvec = torch.tensor(state_dict["cond_vec"], dtype=torch.float32, device=device).unsqueeze(0)
    seqh = torch.tensor(state_dict["seq_hist"], dtype=torch.int64, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _, _, _, _ = net(s2d, cvec, seqh, rl_mode=True)
    logits = logits[0].float().numpy()
    legal = np.asarray(mask, dtype=bool)
    logits = np.where(legal, logits, -1e9)
    if greedy:
        return int(logits.argmax())
    # DirectML 版の Categorical は非合法手を返すことがあるので numpy で自前サンプル
    z = logits - logits.max()
    p = np.exp(z)
    p[~legal] = 0.0
    total = p.sum()
    if total <= 0:
        return int(np.flatnonzero(legal)[0])
    return int(rng.choice(len(p), p=p / total))


# ---------------------------------------------------------------- one kyoku
def play_one_kyoku(env, net, device, seed, rng, grp, rcfg, greedy=False):
    """指定 seed の牌山で東1局を 1 回だけ打ち、p0 の結果を返す。"""
    global _PENDING_SEED
    _PENDING_SEED = seed
    state_dict, mask, cur = env.reset_hanchan()
    _PENDING_SEED = None  # 以降の局は自然な牌山でよい (1 局しか打たないので実際には来ない)

    before_scores = [int(x) for x in env.scores]
    for _ in range(4000):
        a = sample_action(net, state_dict, mask, device, rng, greedy=greedy)
        state_dict, mask, _r, done, cur, info = env.step(a)
        if info.get("hand_done"):
            after = [int(x) for x in env.scores]
            delta = after[0] - before_scores[0]
            g = grp_hand_reward(grp, rcfg, info, seat=0) if grp is not None else float("nan")
            return delta, g, info.get("p0_win", False), info.get("p0_deal_in", False)
        if done:
            break
    return 0, 0.0, False, False


# ------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=120, help="牌山の本数 (グループ数)")
    ap.add_argument("--k", type=int, default=8, help="1 つの牌山あたりの軌跡数")
    ap.add_argument("--greedy", action="store_true", help="貪欲手番 (分散のうち方策サンプリング分を除く)")
    ap.add_argument("--seed0", type=int, default=1000)
    cli = ap.parse_args()

    install_seed_patch()
    device = torch.device("cpu")
    net = load_policy(SL_PATH, device)
    grp = GRPEvaluator(GRP_PATH) if os.path.exists(GRP_PATH) else None
    rcfg = RewardConfig()
    env = MultiAgentMahjongEnvWrapper()
    rng = np.random.default_rng(0)

    deltas = defaultdict(list)   # seed -> [p0 の局収支]
    grps = defaultdict(list)     # seed -> [GRP 報酬]
    wins = defaultdict(list)

    t0 = time.time()
    total = cli.seeds * cli.k
    done_n = 0
    for si in range(cli.seeds):
        seed = cli.seed0 + si
        for _ in range(cli.k):
            d, g, w, di = play_one_kyoku(env, net, device, seed, rng, grp, rcfg,
                                         greedy=cli.greedy)
            deltas[seed].append(d)
            grps[seed].append(g)
            wins[seed].append(1.0 if w else 0.0)
            done_n += 1
        if (si + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {done_n}/{total} 局  ({el:.0f}s, {done_n/el:.1f} 局/s)", flush=True)

    print()
    report("p0 局収支 (点)", deltas, cli.k)
    if grp is not None:
        report("GRP 報酬", grps, cli.k)
    report("p0 和了 (0/1)", wins, cli.k)

    # 牌山を固定した状態で、そもそも結果がどれだけ揺れるかの実感値
    same = sum(1 for s in deltas if len(set(deltas[s])) == 1)
    print(f"\n牌山を固定しても結果が全 {cli.k} 本で完全一致した牌山: "
          f"{same}/{len(deltas)} ({same/len(deltas):.1%})")


def report(name, groups, k):
    """総分散を 牌山間 / 牌山内 に分解する (一元配置分散分析と同じ分解)。"""
    arr = np.array([groups[s] for s in sorted(groups)], dtype=np.float64)  # (S, K)
    S = arr.shape[0]
    grand = arr.mean()
    group_means = arr.mean(axis=1)

    # within: グループ内の偏差平方和 / (S*(K-1))
    within = ((arr - group_means[:, None]) ** 2).sum() / (S * (k - 1))
    # between: グループ平均の分散から within/k を引いた不偏推定
    between_raw = ((group_means - grand) ** 2).sum() / (S - 1)
    between = max(0.0, between_raw - within / k)
    total = between + within

    print(f"=== {name} ===")
    print(f"  全体平均 = {grand:+.4f}   総標準偏差 = {np.sqrt(total):.4f}")
    print(f"  牌山「間」分散 (= 牌運)       = {between:12.4f}   {between/total:6.1%}")
    print(f"  牌山「内」分散 (= 判断+残差)  = {within:12.4f}   {within/total:6.1%}")
    print(f"  -> 同一牌山ベースラインで消える分散の割合: {between/total:.1%}")
    print(f"  -> 残る標準偏差: {np.sqrt(within * (1 - 1/k)):.4f} "
          f"(元 {np.sqrt(total):.4f}, {np.sqrt(within*(1-1/k)/total):.2f} 倍)")
    print()


if __name__ == "__main__":
    sys.exit(main())
