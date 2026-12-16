"""
環境側の特徴量 v2 (env_state_v2.py) を、エンジン自身の記録と突き合わせて確かめる。

  python test_env_v2.py --hanchan 40

牌効率の打ち手 (greedy_agent.py) で対局し、全員の決定で v2 の局面を作って確かめる:
  1. 抽出が例外を出さない (事件列と河の枚数、可視 4 枚超など、抽出器側の検査も通る)
  2. 事件列: 席ごとの打牌・立直・鳴きの数がエンジンと一致し、チー・ポン・大明槓の直前は
     他家の同じ牌の打牌 (牌譜と同じ並び)
  3. 振聴の真値との一致 (エンジンは聴牌者ごとに 捨て牌振聴 / 立直後の見逃し / 同巡の見逃し を持つ):
       捨て牌振聴   == 待ち ∩ 現物 が空でない
       立直後振聴   => 待ち ∩ 立直後通過 が空でない
       同巡振聴     => 待ち ∩ 同巡通過 が空でない
     逆向き (集合に待ちがあるのに振聴でない) も数える。エンジンが「和了できた牌を見逃した」ときだけ
     振聴にするなら、役なしなどで逆向きは起こりうるので、件数を出して判断する
  4. ロン: 和了牌が和了者の S に無く、待ち通道にある
  5. 立直の第 2 段階: 手は 14 枚、ツモ牌あり、宣言牌はまだ河に無い
  6. 速さ: 全席 v1 と全席 v2 の 1 手あたりの時間

終了コード: 0 = 全部通った / 1 = 違反あり / 2 = 確かめる場面が出なかった
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

import numpy as np

import actions as A
import feature_extractor_v2 as F
from env_state_v2 import build_state_v2, meld_kind
from feature_extractor import DECISION_DISCARD, DECISION_RIICHI, parse_tile
from greedy_agent import greedy_action
from mahjong_env import MultiAgentMahjongEnvWrapper


def check_events(w, viol, stats):
    t = w.env.t
    ev = w.v2_log.events
    for s in range(4):
        pl = t.players[s]
        river = list(pl.get_river().river)
        nd = sum(1 for e in ev if e[0] == "discard" and e[1] == s)
        nr = sum(1 for e in ev if e[0] == "riichi" and e[1] == s)
        nc = sum(1 for e in ev if e[0] == "call" and e[1] == s)
        fu = list(pl.get_fuuros())
        n_kakan = sum(1 for f in fu if meld_kind(f) == "kakan")
        if nd != len(river):
            viol.append(f"席 {s} 打牌事件 {nd} != 河 {len(river)}")
        if nr != (1 if any(it.riichi for it in river) else 0):
            viol.append(f"席 {s} 立直事件 {nr} != 河の宣言印")
        if nc != len(fu) + n_kakan:
            viol.append(f"席 {s} 鳴き事件 {nc} != 副露 {len(fu)} + 加槓 {n_kakan}")
    for i, e in enumerate(ev):
        if e[0] == "call" and e[3] in ("chi", "pon", "minkan"):
            stats["call_order_checked"] += 1
            # 加槓のドラは打牌の後にめくれる (天鳳・牌譜とも「打牌 -> ドラ -> ポン」になる) ので飛ばして見る
            j = i - 1
            while j >= 0 and ev[j][0] == "dora":
                j -= 1
            prev = ev[j] if j >= 0 else None
            if not (prev and prev[0] == "discard" and prev[1] != e[1]
                    and parse_tile(prev[2])[0] == parse_tile(e[2])[0]):
                msg = f"鳴き {e} の直前が取った打牌でない: {prev}"
                if msg not in viol:
                    viol.append(msg)


def check_furiten(w, gs, viol, stats, mism):
    t = w.env.t
    gen, rpass, sturn = F.pass_sets(gs)
    for s in range(4):
        pl = t.players[s]
        if s == w.current_player or not pl.is_tenpai():
            continue
        waits = {int(x) for x in pl.atari_tiles}
        if not waits:
            continue
        stats["tenpai_checked"] += 1
        for name, flag, S in (("sutehai", bool(pl.sutehai_furiten), gen[s]),
                              # エンジンは「振聴のまま立直した」ときも立直振聴を立てる (実測)。現物も含めて比べる
                              ("riichi", bool(pl.riichi_furiten), rpass[s] | gen[s]),
                              ("toujun", bool(pl.toujun_furiten), sturn[s])):
            hit = any(S[x] for x in waits)
            if flag and not hit:
                viol.append(f"席 {s} エンジンは {name} 振聴だが、こちらの集合に待ち {sorted(waits)} が無い")
            if hit and not flag:
                mism[name] += 1
            if flag:
                stats[f"{name}_flag"] += 1


def run_games(n_hanchan, seed, features, check=True):
    w = MultiAgentMahjongEnvWrapper(seat_features=features)
    rng = np.random.default_rng(seed)
    viol, stats, mism = [], Counter(), Counter()
    done = 0
    w.reset_hanchan(seed=seed)
    steps = 0
    t0 = time.perf_counter()
    while done < n_hanchan:
        legal = [int(x) for x in np.nonzero(w._get_mask())[0]]
        if not legal:
            done += 1
            w.reset_hanchan(seed=seed + done)
            continue
        if check:
            gs = build_state_v2(w)
            try:
                out = F.FeatureExtractorV2().extract(gs)
            except Exception as exc:  # noqa: BLE001
                viol.append(f"抽出の例外: {type(exc).__name__}: {exc}")
                out = None
            stats["states"] += 1
            if w.current_player == w.current_player and len(viol) < 50:
                check_events(w, viol, stats)
            if gs.decision_type == DECISION_DISCARD:
                check_furiten(w, gs, viol, stats, mism)
            if gs.decision_type == DECISION_RIICHI:
                stats["riichi_stage2"] += 1
                me = w.current_player
                river = list(w.env.t.players[me].get_river().river)
                if len(gs.closed_hand) != 14 - 3 * len(gs.players[me].melds) or gs.drawn_tile is None:
                    viol.append(f"立直第 2 段階: 手 {len(gs.closed_hand)} 枚 / ツモ {gs.drawn_tile}")
                if any(it.riichi for it in river):
                    viol.append("立直第 2 段階なのに宣言牌が河にある")
        a = greedy_action(w, rng, call_rate=0.3)
        if check and a == A.RON and out is not None:
            stats["ron"] += 1
            me = w.current_player
            t_id = parse_tile(gs.last_action_tile)[0]
            gen, rpass, sturn = F.pass_sets(gs)
            if rpass[me, t_id] or sturn[me, t_id]:
                viol.append(f"ロン牌 {gs.last_action_tile} が和了者の立直後通過/同巡通過に入っている")
            if gen[me, t_id]:
                # 自分の捨て牌で待っているのにロンできた = エンジンの捨て牌振聴の判定漏れ (本物の規則では不可)
                stats["engine_allowed_sutehai_furiten_ron"] += 1
            if out["state_u8"][F.CH_EFF_WAIT, t_id] != 1:
                viol.append(f"ロン牌 {gs.last_action_tile} が待ち通道に無い")
        w.step(a)
        steps += 1
    dt = (time.perf_counter() - t0) / max(1, steps)
    return viol, stats, mism, dt, steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hanchan", type=int, default=40)
    ap.add_argument("--seed", type=int, default=90000)
    args = ap.parse_args()

    viol, stats, mism, _, steps = run_games(args.hanchan, args.seed, ("v2",) * 4)
    print(f"{args.hanchan} 半荘 {steps:,} 手  {dict(stats)}")
    print(f"逆向き (集合に待ちがあるのにエンジンは振聴でない): {dict(mism)}")
    print(f"違反 {len(viol)} 件")
    for v in viol[:20]:
        print("  ", v)

    n_speed = max(4, args.hanchan // 4)
    _, _, _, dt1, _ = run_games(n_speed, args.seed + 7, ("v1",) * 4, check=False)
    _, _, _, dt2, _ = run_games(n_speed, args.seed + 7, ("v2",) * 4, check=False)
    print(f"1 手あたり (打ち手の計算込み): 全席 v1 {dt1 * 1e3:.3f} ms / 全席 v2 {dt2 * 1e3:.3f} ms")

    if viol:
        return 1
    if stats["ron"] == 0 or stats["riichi_stage2"] == 0 or stats["call_order_checked"] == 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
