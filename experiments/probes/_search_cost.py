"""展開探索の実現可能性: 1 手あたりのコストを実測する。

Table は deepcopy も pickle もできない (C++ バインディング) ので、
現局面から枝分かれするには「固定 seed で牌山を再現し、
開局からの行動列を再生して分岐点まで戻す」しかない。

測るもの:
  A. エンジンだけの速度 (再生 1 手あたり何マイクロ秒か)
  B. 分岐点まで再生するコスト (局の進行度に依存)
  C. ネットワーク 1 回の推論コスト
  D. 上記から、K 回の展開に必要な時間を見積もる

判断の分かれ目:
  1 決定あたり 1 秒を超えると、600 半荘の評価 (p0 の決定点は 1 半荘で 150+) が
  丸一日以上になり、実験のループが回らない。
"""


from __future__ import annotations

# experiments/probes/ から実行しても親のモジュール (models, mahjong_env ...) を
# 読めるようにする。python は「スクリプトのあるディレクトリ」を sys.path に入れる
# ので、リポジトリ直下を明示的に足す必要がある。
import pathlib as _pl
import sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))

import os
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pymahjong as pm  # noqa: E402
import torch  # noqa: E402

from models import SmartMahjongMultiTaskNet  # noqa: E402


def fresh(seed):
    t = pm.Table()
    t.set_seed(seed)
    t.game_init_with_config([], [25000] * 4, 0, 0, 0, 0)
    return t


def play_random(t, n_steps, rng):
    """エンジンだけで n 手進める。行動列を返す (再生用)。"""
    acts = []
    for _ in range(n_steps):
        if t.get_phase() >= 16:      # 局が終わっている
            break
        ph = t.get_phase()
        opts = t.get_self_actions() if ph < 4 else t.get_response_actions()
        if not opts:
            break
        i = int(rng.integers(len(opts)))
        t.make_selection(i)
        acts.append(i)
    return acts


def replay(seed, acts):
    t = fresh(seed)
    for i in acts:
        if t.get_phase() >= 16:
            break
        opts = t.get_self_actions() if t.get_phase() < 4 else t.get_response_actions()
        if not opts:
            break
        t.make_selection(min(i, len(opts) - 1))
    return t


def main():
    rng = np.random.default_rng(0)

    # ---- A. エンジンだけの 1 手コスト ----
    n_probe, steps = 30, 40
    t0 = time.perf_counter()
    total_steps = 0
    for s in range(n_probe):
        t = fresh(1000 + s)
        total_steps += len(play_random(t, steps, rng))
    dt = time.perf_counter() - t0
    us_per_step = dt / max(1, total_steps) * 1e6
    print(f"A. エンジンのみ: {total_steps} 手 / {dt:.3f}s  ->  {us_per_step:.1f} us/手")

    # ---- B. 分岐点まで再生するコスト ----
    t = fresh(4242)
    acts = play_random(t, 60, rng)
    print(f"\nB. 分岐点まで再生 (行動列 {len(acts)} 手):")
    for k in (10, 30, len(acts)):
        k = min(k, len(acts))
        t0 = time.perf_counter()
        reps = 200
        for _ in range(reps):
            replay(4242, acts[:k])
        dt = (time.perf_counter() - t0) / reps
        print(f"   {k:3d} 手ぶん再生: {dt*1000:.3f} ms/回")

    # ---- C. ネットワーク 1 回の推論 ----
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    net.eval()
    s2d = torch.zeros(1, 256, 4, 9)
    cv = torch.zeros(1, 16)
    sq = torch.zeros(1, 72, dtype=torch.int64)
    with torch.no_grad():
        for _ in range(3):
            net(s2d, cv, sq, rl_mode=True)
        t0 = time.perf_counter()
        reps = 30
        for _ in range(reps):
            net(s2d, cv, sq, rl_mode=True)
        ms_net = (time.perf_counter() - t0) / reps * 1000
    print(f"\nC. ネットワーク推論 (バッチ 1, CPU): {ms_net:.2f} ms/回")

    # ---- D. 見積もり ----
    # 1 局の残りは平均して約 60 手 (4 家合計)。
    remain = 60
    print("\nD. 1 決定あたりの見積もり (候補 14 手 x K 回展開, 局末まで)")
    print(f"   {'K':>4s} {'軽い展開(エンジンのみ)':>24s} {'重い展開(NN 毎手)':>22s}")
    for K in (1, 5, 20, 100):
        light = 14 * K * remain * us_per_step / 1e6
        heavy = 14 * K * remain * ms_net / 1000
        print(f"   {K:4d} {light:20.2f} s {heavy:20.1f} s")
    print("\n   参考: 1 半荘で p0 の決定点は 150+。600 半荘の評価なら x 90,000。")


if __name__ == "__main__":
    main()
