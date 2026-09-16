"""N 局を歩調を合わせて進め、前向きを batch にまとめる評価。

【なぜ要るか 2026-09-07】第十九段で測ったところ、評価の実時間の **98.6%**
はモデルの前向きで、環境の駒進めは 0.49 秒/半荘しかない。
その前向きが 1 手ずつ batch=1 で、しかも CPU で回っていた
(RX 9070 XT は丸ごと遊んでいた)。実測:

    現行 (CPU 1 スレッド batch=1) x 12 本   472.6 局面/秒   1.00x
    CPU 全スレッドで batch にまとめる       688.3 局面/秒   1.46x
    DirectML batch=32                     5724.5 局面/秒  12.11x

**batch にまとめること自体はほぼ無価値** (12 過程が既に 16 物理コアを
埋めている)。利得は全部 GPU から来る。Amdahl を掛けて全体で約 10.4 倍。

【なぜ別ファイルなのか】rl_ppo_trainer.py の評価経路は
**15,012 半荘の履歴が乗っている物差し**なので、1 バイトも触らない。
新しい経路をここに作り、同じ種で同じ順位が出ることを確かめてから使う。

【同じ局の 4 席は batch にできない】席は順番に打つので、
まとめられるのは **局をまたいだぶん** だけ。1 tick で
  席 0 が手番の局 -> 評価対象のモデル
  席 1-3 が手番の局 -> 対戦相手 (SL)
の 2 群に分け、それぞれ 1 回の前向きにまとめる。

【種は現行と同じ式】base + slot_id * 1_000_000 + idx。
slot を 12、1 slot あたり 417 にすれば第十九段 第 1 回と同じ種の集合になる。
だから eval_r1_v3.csv と逐行突き合わせられる。

【時間方向にも分けられる 2026-09-10】--idx-offset。第二十三段 確認段の
λ=10 腕は 40% まで進んだところで **機械が勝手に再起動して** 全部消えた
(Kernel-Power 109 が 09:30/09:31/09:32 の三回、最終起動 09:32:25)。
断片は最後まで走ってから初めて CSV を書くので、失ったのは約 3.8 時間ぶん。
どんな外し方をしても再起動は越えられないので、直すべきは「1 回に賭ける量」。
idx_offset を 0/141/282 と分ければ 1 回あたり約 1.3 時間になり、
**種の集合は 423 を一息に回したのと完全に同じ** (種は idx にしか依らない)。

【対応していない旗は黙って無視せず落とす】SUIT_SYMMETRIZE と
ORACLE_DEGRADE_KEEP はこの経路に入れていない。黙って無視すると
「旗を渡したのに効いていない」という第十三段の事故を繰り返す。

【立直 bias / 鳴き bias / oracle を足した 2026-09-12】第二十五段 (立直 bias を
v4 で測り直す) と第二十六段 (v4 の oracle 天井) のため。
bias は包み (PolicyInferenceWrapper) が既に持っていたので CLI を通しただけ。
oracle は旧経路と同じ順序 —— 包みの出力から真の危険度を引く —— で入れた。
**どちらも旧経路との逐行一致を verify_batched_knobs.py で確かめてから使う。**
それまでの λ>0 の評価 (第二十三・二十四段) も旧経路と突き合わせたことは
一度も無かったので、ついでにそれも確かめる。
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

import actions as A
from mahjong_env import MultiAgentMahjongEnvWrapper
from models import SmartMahjongMultiTaskNet
from reward import rank_of
from rl_ppo_trainer import (PolicyInferenceWrapper, _true_danger34,
                            infer_net_config, load_policy_state)


class Slot:
    """1 本ぶんの対局系列。現行の worker 1 本に対応する。

    【slot_id が種を決める 2026-09-08】種 = base + slot_id*1e6 + idx。
    過程を分けるときは slot_id をずらして担当を割る (--slot-offset)。
    こうすると 8 過程 x 32 slot は slot_id 0..255 を隙間なく覆い、
    種の集合は「1 過程 x 256 slot」と完全に同じになる。
    """

    def __init__(self, slot_id: int, n_games: int, seed_base: int | None,
                 idx_offset: int = 0, seat_features=("v1", "v1", "v1", "v1")):
        self.slot_id = slot_id
        self.n_games = n_games
        self.seed_base = seed_base
        self.idx_offset = int(idx_offset)
        # 席 0 は A の重み、席 1-3 は B の重みの特徴量の版で局面を作る
        self.env = MultiAgentMahjongEnvWrapper(seat_features=tuple(seat_features))
        self.done_games = 0
        self.rows = []           # (seed, rank, net)
        self.win = 0
        self.deal_in = 0
        self.kyoku = 0
        self.cur_seed = self.seed_for(0)
        self.state, self.mask, self.player = self.env.reset_hanchan(seed=self.cur_seed)

    def seed_for(self, idx: int):
        if self.seed_base is None:
            return None
        return (int(self.seed_base) + self.slot_id * 1_000_000
                + self.idx_offset + idx)

    @property
    def active(self) -> bool:
        return self.done_games < self.n_games

    def step(self, action: int):
        nxt, nmask, _r, done, nplayer, info = self.env.step(action)
        if info["p0_win"]:
            self.win += 1
        if info["p0_deal_in"]:
            self.deal_in += 1
        if info["hand_done"]:
            self.kyoku += 1
        if done:
            score = self.env.scores[0]
            rank = rank_of(self.env.scores, seat=0) + 1
            self.rows.append((self.cur_seed, rank, int(score - 25000)))
            self.done_games += 1
            if self.active:
                self.cur_seed = self.seed_for(self.done_games)
                nxt, nmask, nplayer = self.env.reset_hanchan(seed=self.cur_seed)
        self.state, self.mask, self.player = nxt, nmask, nplayer


def _stack(slots, device):
    s2d = torch.from_numpy(
        np.stack([s.state["state_2d"] for s in slots]).astype(np.float32)).to(device)
    cv = torch.from_numpy(
        np.stack([s.state["cond_vec"] for s in slots]).astype(np.float32)).to(device)
    sq = torch.from_numpy(
        np.stack([s.state["seq_hist"] for s in slots]).astype(np.int64)).to(device)
    mk = torch.from_numpy(
        np.stack([s.mask for s in slots]).astype(np.float32)).to(device)
    return s2d, cv, sq, mk


def _oracle_corr(grp, shanten_calc, p_out):
    """群の各局について真の危険度 (54 次元) を作る。

    旧経路と同じ詰め方: 0..33 は牌ごとの危険度、34..36 (赤 5 の打牌) は
    5m/5p/5s (4/13/22) の危険度を写す、残りは 0。
    """
    corr = np.zeros((len(grp), p_out.shape[1]), dtype=np.float32)
    for i, s in enumerate(grp):
        d = _true_danger34(s.env, shanten_calc)
        corr[i, :34] = d
        corr[i, 34], corr[i, 35], corr[i, 36] = d[4], d[13], d[22]
    return torch.from_numpy(corr).to(device=p_out.device, dtype=p_out.dtype)


def batched_evaluate(ckpt_a, ckpt_b, total_hanchan, n_slots, device,
                     seed_base, dump_path=None, danger_lambda=0.0, gate="none",
                     riichi_bias=0.0, call_bias=0.0, gate_threshold=0.5,
                     progress_every=200, slot_offset=0, idx_offset=0,
                     oracle_danger_lambda=0.0):
    if os.environ.get("SUIT_SYMMETRIZE", "") == "1":
        raise SystemExit("★ SUIT_SYMMETRIZE はこの経路で未対応。黙って無視しない")
    if float(os.environ.get("ORACLE_DEGRADE_KEEP", "1.0")) < 1.0:
        raise SystemExit("★ ORACLE_DEGRADE_KEEP はこの経路で未対応")

    per_slot = total_hanchan // n_slots
    if per_slot * n_slots != total_hanchan:
        raise SystemExit(f"★ {total_hanchan} は slot 数 {n_slots} で割り切れない。"
                         "種の集合がずれるので拒む")

    # 【idx_offset が slot の枠を跨いではいけない 2026-09-10】
    # 種 = base + slot_id*1e6 + idx_offset + idx。idx_offset + per_slot が
    # 1e6 を超えると、この slot の後ろのほうの種が **次の slot の先頭と重なる**。
    # 重なった種は「別の対局のはずが同じ牌山」になり、対応のある検定の
    # 前提 (種の集合が両腕で同一かつ重複なし) が静かに崩れる。
    if idx_offset < 0:
        raise SystemExit(f"★ idx_offset={idx_offset} が負")
    if idx_offset + per_slot > 1_000_000:
        raise SystemExit(
            f"★ idx_offset={idx_offset} + 1 slot あたり {per_slot} が 1e6 を超える。"
            "次の slot_id の種域に食い込むので拒む")

    sa = load_policy_state(ckpt_a)[1]
    sb = load_policy_state(ckpt_b)[1]
    # 【特徴量 v2 2026-09-17】入力の形まで重みから読み、席ごとの特徴量の版を環境に渡す
    # (v1 の重みなら構成は従来と同じ: 256 通道 / 18 塊 / infer_net_config の頭)
    from models import feature_version_of, infer_arch_config
    arch_a, arch_b = infer_arch_config(sa), infer_arch_config(sb)
    fa, fb = feature_version_of(arch_a), feature_version_of(arch_b)
    ca, cb = infer_net_config(sa), infer_net_config(sb)
    ma = SmartMahjongMultiTaskNet(**arch_a).to(device)
    mb = SmartMahjongMultiTaskNet(**arch_b).to(device)
    ma.load_state_dict(sa)      # strict のまま。読めたことが構成推定の証拠
    mb.load_state_dict(sb)
    ma.eval()
    mb.eval()
    wa = PolicyInferenceWrapper(ma, danger_lambda, gate,
                                riichi_bias, call_bias, gate_threshold).to(device)
    wb = PolicyInferenceWrapper(mb).to(device)
    wa.eval()
    wb.eval()

    print(f"[Batched] {ckpt_a} vs {ckpt_b}")
    print(f"  席 0 の構成: {ca}")
    print(f"  席 1-3 の構成: {cb}")
    print(f"  特徴量: 席 0 = {fa} / 席 1-3 = {fb}")
    print(f"  slot {slot_offset}..{slot_offset + n_slots - 1} x {per_slot} 半荘 "
          f"= {total_hanchan} / 装置 {device}")
    print(f"  idx {idx_offset}..{idx_offset + per_slot - 1}")

    shanten_oracle = None
    if oracle_danger_lambda > 0.0:
        from mahjong.shanten import Shanten
        shanten_oracle = Shanten()
        print(f"  oracle danger λ = {oracle_danger_lambda} (上界の測定。真の危険度で引く)")
    if riichi_bias or call_bias:
        print(f"  立直 bias {riichi_bias} / 鳴き bias {call_bias}")

    slots = [Slot(slot_offset + i, per_slot, seed_base, idx_offset,
                  seat_features=(fa, fb, fb, fb))
             for i in range(n_slots)]
    done_total = 0
    ticks = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        while True:
            act = [s for s in slots if s.active]
            if not act:
                break
            # 席 0 が手番の局と、席 1-3 が手番の局に分ける。
            g0 = [s for s in act if s.player == 0]
            g1 = [s for s in act if s.player != 0]
            for grp, w in ((g0, wa), (g1, wb)):
                if not grp:
                    continue
                s2d, cv, sq, mk = _stack(grp, device)
                p_out = w(s2d, cv, sq)[0]
                if w is wa and oracle_danger_lambda > 0.0:
                    # 【上界の測定】旧経路 (_evaluation_worker_impl) と同じ順序:
                    # 包みの出力 (予測 λ と定数の偏りが既に入っている) から
                    # 真の危険度を λ_oracle 倍だけ引く。席 0 の群だけ。
                    p_out = p_out - oracle_danger_lambda * _oracle_corr(
                        grp, shanten_oracle, p_out)
                masked = p_out + (1.0 - mk) * -1e9
                acts = torch.argmax(masked, dim=-1).cpu().numpy()
                for s, a in zip(grp, acts):
                    s.step(int(a))
            ticks += 1
            nd = sum(s.done_games for s in slots)
            if progress_every and nd // progress_every != done_total // progress_every:
                el = time.perf_counter() - t0
                print(f"  {nd:,}/{total_hanchan:,} 半荘  {el:.0f}s  "
                      f"{nd/max(el,1e-9):.2f} 半荘/秒", flush=True)
            done_total = nd

    el = time.perf_counter() - t0
    rows = [r for s in slots for r in s.rows]
    rows.sort(key=lambda r: (r[0] is None, r[0]))
    ranks = np.array([r[1] for r in rows], dtype=np.float64)
    nets = np.array([r[2] for r in rows], dtype=np.float64)
    kyoku = sum(s.kyoku for s in slots)
    wins = sum(s.win for s in slots)
    deals = sum(s.deal_in for s in slots)

    if dump_path:
        with open(dump_path, "w", encoding="utf-8", newline="") as fh:
            fh.write("seed,rank,net\n")
            for sd_, rk, nt in rows:
                fh.write(f"{sd_},{rk},{nt}\n")
        print(f"[Batched] 半荘ごとの結果を {dump_path} に書いた ({len(rows)} 行)")

    print(f"[Batched] {len(rows):,} 半荘 / {ticks:,} tick / {el:.1f}s "
          f"= {len(rows)/el:.2f} 半荘/秒")
    return (float(ranks.mean()), float(nets.mean()),
            wins / max(1, kyoku), deals / max(1, kyoku))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True, help="0 席に座らせる重み")
    ap.add_argument("--ckpt-b", default="sl_baseline_frozen.pth", help="1-3 席")
    ap.add_argument("--hanchan", type=int, default=5004)
    ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--slot-offset", type=int, default=0,
                    help="担当する slot_id の先頭。過程を分けるときに使う。"
                         "種 = base + slot_id*1e6 + idx_offset + idx なので、"
                         "重ならないように割ること")
    ap.add_argument("--idx-offset", type=int, default=0,
                    help="担当する idx の先頭。1 腕を時間方向に分割して "
                         "途中で落ちても失う量を減らすために使う。"
                         "同じ slot 群で idx_offset を 0/141/282 と分ければ、"
                         "種の集合は 1 回で 423 を回したのと完全に同じになる")
    ap.add_argument("--device", default="cpu", choices=["cpu", "dml"])
    ap.add_argument("--eval-seed", type=int, default=20260907)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--danger-lambda", type=float, default=0.0)
    ap.add_argument("--riichi-bias", type=float, default=0.0,
                    help="立直宣言の logit に足す定数。0 席だけ。既定 0 = 従来どおり")
    ap.add_argument("--call-bias", type=float, default=0.0,
                    help="鳴き (チー/ポン/カン) の logit に足す定数。0 席だけ")
    ap.add_argument("--oracle-danger-lambda", type=float, default=0.0,
                    help="真の危険度で打牌 logit を引く (上界の測定専用)。0 席だけ")
    ap.add_argument("--gate", default="none",
                    choices=["none", "tenpai", "value", "turn", "turn_hard"])
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU のスレッド数。0 で既定のまま")
    cli = ap.parse_args()

    if cli.threads:
        torch.set_num_threads(cli.threads)
    if cli.device == "dml":
        import torch_directml
        dev = torch_directml.device()
    else:
        dev = torch.device("cpu")

    res = batched_evaluate(
        cli.ckpt_a, cli.ckpt_b, cli.hanchan, cli.slots, dev,
        seed_base=cli.eval_seed, dump_path=cli.dump,
        danger_lambda=cli.danger_lambda, gate=cli.gate,
        riichi_bias=cli.riichi_bias, call_bias=cli.call_bias,
        slot_offset=cli.slot_offset, idx_offset=cli.idx_offset,
        oracle_danger_lambda=cli.oracle_danger_lambda)
    print(f"[Batched] 結果: {res}")


if __name__ == "__main__":
    main()
