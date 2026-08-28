"""局面から枝分かれして、複数の展開を **足並みを揃えて** 進める道具。

【なぜ足並みを揃えるのか】
展開を 1 本ずつ回すと、ネットワーク推論が batch 1 になる。実測 26.7 ms/回
(評価が同時に走っていると 48 ms) なので、40 手の展開 1 本で約 1.9 秒、
候補 4 手 x 20 展開なら 1 決定に 154 秒かかり、実験として成立しない。

同じ手数目の局面を全部まとめて 1 回の推論に入れれば、DirectML の実測で
6,007 局面/秒 出る。80 本を並走させると 1 手あたり 80/6007 = 13 ms、
40 手で 0.5 秒。**300 倍速い**。展開探索が実験として成立するかどうかは、
ここを揃えられるかにかかっている。

【枝分かれの仕組み】
pymahjong の Table は C++ 束縛で deepcopy も pickle もできない
(2026-08-28 に実測して確認)。だから現局面を作り直すには
「同じ種で開局し、そこまでの行動列を再生する」しかない。
再生は 0.77〜2.07 ms (局の進み具合による) で、展開そのものより十分安い。

`reshuffle_yama(r)` は **四家の手牌をそのままに、未見の牌山だけ切り直す**
(これも実測で確認済み)。つまりこの道具で作れるのは
**他家の手牌を知っている展開** であって、そのまま打ち手には使えない。
天井を測る (完全情報でどれだけ得するか) ためのものである。
"""

from __future__ import annotations

import numpy as np
import torch

from mahjong_env import MultiAgentMahjongEnvWrapper


class BranchableEnv(MultiAgentMahjongEnvWrapper):
    """局の初期条件を指定して開局し、行動列を再生できる env。

    mahjong_env.py には手を入れない。評価の worker が spawn 時に
    読み直すので、走行中に触ると連鎖が飛ぶため。
    """

    def start_kyoku(self, spec: dict) -> None:
        """`spec` の局を、元と同じ牌山で開き直す。"""
        self._seed_base = spec["seed_base"]
        self.scores = np.array(spec["scores"], dtype=np.int64)
        self.oya = spec["oya"]
        self.bakaze = spec["bakaze"]
        self.kyoku = spec["kyoku"]
        self.honba = spec["honba"]
        self.kyotaku = spec["kyotaku"]
        self.kyoku_count = spec["kyoku_count"]
        self.is_hanchan_done = False
        self.reconcile_added = 0
        self.reconcile_removed = 0
        self._reset_hand_internal()

    def replay(self, actions) -> None:
        for a in actions:
            self.step(int(a))

    def reshuffle_future(self, r: int) -> None:
        """未見の牌山だけ切り直す。手牌と河はそのまま。"""
        self.env.t.reshuffle_yama(int(r))

    def snapshot(self):
        return self._get_state_dict(), self._get_mask(), self.current_player


def _stack(states, device):
    s2d = torch.from_numpy(np.stack([s["state_2d"] for s in states])).to(device)
    cv = torch.from_numpy(np.stack([s["cond_vec"] for s in states])).to(device)
    sq = torch.from_numpy(np.stack([s["seq_hist"] for s in states])).to(device)
    return s2d, cv, sq


@torch.no_grad()
def rollout_lockstep(envs, model, device, max_steps: int = 400):
    """`envs` を足並みを揃えて局末まで進め、p0 の局収支を返す。

    四家とも `model` が打つ (評価の相手席と同じ扱い)。
    終わった env から抜けていくので、batch は自然に縮む。
    """
    n = len(envs)
    payoff = [None] * n
    cur = [e.snapshot() for e in envs]
    active = [i for i in range(n)]

    for _ in range(max_steps):
        if not active:
            break
        states = [cur[i][0] for i in active]
        s2d, cv, sq = _stack(states, device)
        p_out, _v, _t, _d, _w = model(s2d, cv, sq, True)
        masks = torch.from_numpy(np.stack([cur[i][1] for i in active])).to(device)
        acts = torch.argmax(p_out.float() + (1.0 - masks) * -1e9, dim=-1).tolist()

        still = []
        for slot, i in enumerate(active):
            sd, mask, _rew, _done, cp, info = envs[i].step(int(acts[slot]))
            if info["hand_done"]:
                payoff[i] = float(info["hand_payoff_p0"])
            else:
                cur[i] = (sd, mask, cp)
                still.append(i)
        active = still

    # max_steps で打ち切られた枝は 0 とみなす (実測では起きないはず)
    return [0.0 if p is None else p for p in payoff], len(active)
