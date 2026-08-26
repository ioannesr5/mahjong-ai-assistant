"""AWR による離線 RL の学習器。

    損失 = AWR 方策損失 + 補助頭の通常 SL 損失 (+ 任意で SL への KL 錨)
    AWR 方策損失 = -log pi(a|s) * w,  w = exp(A/beta) を batch 内で平均 1 に正規化
    A = R - V(s)

【supervised_trainer.py を書き換えず、読み込んで使う理由】
SL は 60 時間かけて走っている最中で、落ちて再起動すると **その時点のディスク上の
コードを読む**。共有部分を書き換えると、自分の入れた不具合がそのまま SL に乗る。
Dataset / Sampler / atomic_save は import するだけにして、あちらには一切触らない。

【優位性の帰属には偏りがある — 設計を左右するので先に書く】
R には牌譜由来の値しか使えないが、
    target_score       … その局の収支      -> 同じ局の全決定が同じ R を共有
    target_score_final … 終局の順位点      -> 同じ半荘の全決定が同じ R を共有
つまり A の局内での差は V(s) の差からしか出ない。
探針で「他家の待ちに刺さった打牌は A が有意に低い」(Cohen's d = -0.615, z = -7.57)
と出たのは、その 1 手が悪いと直接測れたからではなく、
**放銃した局は R が低く、その局の全ての手がまとめて下げられる** から。
良い手も巻き添えで下がる。これは時序信用分配の問題で、消せない。

そこから来る設計:
  * 局の跨りは半荘より短いので target_score のほうが信用が締まる。
    既定を 0.5/0.5 ではなく局収支寄りにできるよう --reward-mix を用意した
  * 偏りは消せないので **測れる** ようにする。--diagnose で局内分散と局間分散を
    分けて出す。局内分散がほぼ 0 なら、AWR は「手」ではなく「局」しか
    区別できていないことになり、そこが上限になる

【なぜ PPO ではなくこれか】
PPO は 12 組の単変数対照で SL の 2.50 を越えられなかった。逐局回報が本質的に
予測不能 (上帝視角を足しても explained_var +0.016) なので価値関数が効かず、
優位性が運の写しになる。AWR は環境と相互作用しないので、自己対局の対称性からくる
構造的なゼロ期待 (四家同策 -> E[順位] = 2.50) を踏まない。

usage:
    python awr_trainer.py --beta 1.2 --max-steps 20000
    python awr_trainer.py --diagnose --n 50000      # 優位性の帰属を測るだけ
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
from torch.utils.data import DataLoader
from tqdm import tqdm

from awr import awr_policy_loss, beta_for_target_ess, predicted_ess
from models import SmartMahjongMultiTaskNet
# SL 側には触らない。読むだけ。
from supervised_trainer import (
    MahjongSupervisedDataset, ResumableRandomSampler, atomic_save,
)

SL_INIT = "sl_baseline_frozen.pth"
HISTORY = "awr_history.csv"
STATE = "awr_train_state.pth"
OUT = "smart_mahjong_awr.pth"


class TemporalDataset(MahjongSupervisedDataset):
    """時系列キーも返す版。supervised_trainer には触らず継承で足す。

    h5 には game_id / kyoku_id / step_id / actor が最初から入っているのに、
    SL の Dataset は返していなかった (SL には要らないので当然)。
    この 4 つが揃うと (s_t, a_t, s_{t+1}) を正確に組み直せる:
        (game_id, kyoku_id)        1 局を一意に決める
        actor                      同じ打ち手の決定だけを繋ぐ
        step_id                    局内の順番
    data_builder は imap_unordered なので牌譜どうしの順序は保証されないが、
    このキーで並べ直せるので問題にならない。
    """

    def __getitem__(self, idx):
        item = super().__getitem__(idx)      # ここで _ensure_open() 済み
        f = self.file
        for name, dtype in (("game_id", torch.long), ("kyoku_id", torch.long),
                            ("step_id", torch.long), ("actor", torch.long)):
            item[name] = torch.tensor(int(f[name][idx]), dtype=dtype)
        return item


def load_sl_weights(path: str):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for k in ("model_state_dict", "state_dict", "model", "policy"):
            if k in sd:
                sd = sd[k]
                break
    return sd


def build_net(device, weights=None):
    net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, dropout_p=0.30)
    if weights is not None:
        net.load_state_dict(weights)
    return net.to(device)


def rewards_from_batch(batch, mix: float, device) -> torch.Tensor:
    """R = mix * 局収支 + (1-mix) * 順位点。

    mix=1.0 なら局収支のみ。局のほうが半荘より跨りが短いぶん信用分配が締まるが、
    そのぶん「今の局を捨てて次に賭ける」ような判断は評価できなくなる。
    探針は 0.5/0.5 (SL の value 目標と同配合) で測っている。

    【重要 — mix と beta は独立ではない】
    実効サンプル数は ESS/N = exp(-(sigma/beta)^2) で、sigma/beta だけで決まる。
    mix を変えると R の構成が変わるので sigma が変わり、beta を据え置いても
    実効サンプル数が動く。偽データでの実測 (beta=1.2 固定):

        mix=1.0 (局収支のみ)  ESS 0.94    <- 局収支は振れ幅が小さい
        mix=0.5 (既定)        ESS 0.87
        mix=0.0 (順位点のみ)  ESS 0.69    <- 順位点は -1.8..+1.2 で振れ幅が大きい

    つまり **mix と beta を独立な軸として掃引すると結論を取り違える**。
    片方を変えたら、diagnose が出す sigma から beta を計算し直すこと
    (beta_for_target_ess を使う)。比べるべきは「同じ beta」ではなく
    「同じ実効サンプル数」の条件どうしである。
    """
    score = batch["target_value"].to(device).float()
    final = batch["target_value_final"].to(device).float()
    return mix * score + (1.0 - mix) * final


@torch.no_grad()
class IndexedSubset(torch.utils.data.Dataset):
    """元の Dataset の先頭 n 件だけを見せ、標本の索引も一緒に返す。

    【なぜ要るか】delta は事前計算した配列から索引で引く。
    DataLoader はランダム抽出なので、どの標本だったかが batch の中に
    残っていないと引けない。先頭 n 件に絞るのは、事前計算が
    全量に届かない (105M 件は 27 時間かかる) ため。
    """

    def __init__(self, base, n: int):
        self.base, self.n = base, int(n)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        d = self.base[i]
        d["sample_index"] = np.int64(i)
        return d


def diagnose(args, device):
    """優位性が「手」を区別できるのかを、2 つの定義について測る。

    定義 1 — モンテカルロ  A_mc = R - V(s)
        R は同じ局の全決定で共有されるので、局内の差は V(s) の差からしか出ない。
        局内分散 / 全分散 が「手を区別できる余地」そのもの。

    定義 2 — 時序差分     delta_t = r_t + V(s_{t+1}) - V(s_t)
        局の途中に即時報酬は無いので局内では delta_t = V(s_{t+1}) - V(s_t)、
        局の最後だけ delta_T = R - V(s_T)。**定義からして 1 手ごと**で、
        R の共有に縛られない。ここが定義 1 との決定的な差。
        V の逐局回報に対する説明力は低い (explained_var -1.53) が、delta が要求
        するのは「隣り合う状態の V の相対変化」だけで、要求はずっと弱い。

    判定 (どちらの定義でも同じ問いを立てる):
        その優位性は「他家の待ちに刺さった打牌」を **同じ局の中で** 見分けるか。
        局を跨いだ比較だと「放銃した局は R が低い」だけで差が出てしまい、
        1 手を見ているのか局を見ているのか区別できない。探針が測ったのは
        こちら (Cohen's d = -0.615)。ここでは局内に層別して測り直す。
    """
    ds = TemporalDataset(os.path.join(args.data, "val_dataset.h5"), is_train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    net = build_net(device, load_sl_weights(args.init)).eval()

    cols = {k: [] for k in ("v", "r", "game", "kyoku", "step", "actor",
                            "dtype", "act", "hit")}
    seen = 0
    for batch in tqdm(loader, desc="診断", leave=False):
        s2d = batch["state_2d"].to(device).float()
        cv = batch["cond_vec"].to(device).float()
        sq = batch["seq_hist"].to(device)
        _, v, _, _, _ = net(s2d, cv, sq, rl_mode=False)
        cols["v"].append(v.squeeze(-1).float().cpu().numpy())
        cols["r"].append(rewards_from_batch(batch, args.reward_mix, device).cpu().numpy())
        for src, dst in (("game_id", "game"), ("kyoku_id", "kyoku"),
                         ("step_id", "step"), ("actor", "actor"),
                         ("decision_type", "dtype"), ("target_action", "act")):
            cols[dst].append(batch[src].numpy())
        # 打った牌が誰かの待ちに一致したか (target_waits は 3x34)
        w = batch["target_waits"].numpy().reshape(-1, 3, 34)
        a = batch["target_action"].numpy()
        ok = (a >= 0) & (a < 34)
        hit = np.zeros(len(a), dtype=bool)
        hit[ok] = w[ok][np.arange(ok.sum()), :, a[ok]].sum(1) > 0
        cols["hit"].append(hit)
        seen += len(a)
        if seen >= args.n:
            break

    d = {k: np.concatenate(v) for k, v in cols.items()}
    V = d["v"].astype(np.float64)
    R = d["r"].astype(np.float64)
    adv_mc = R - V

    # --- 局と手番の並べ直し -------------------------------------------
    # (game, kyoku) が 1 局、そのなかで actor ごとに step 順に並べる
    order = np.lexsort((d["step"], d["actor"], d["kyoku"], d["game"]))
    kyoku_key = d["game"].astype(np.int64) * 1000 + d["kyoku"]
    seat_key = kyoku_key * 8 + d["actor"]

    print("\n" + "=" * 70)
    n_kyoku = len(np.unique(kyoku_key))
    print(f"{len(V):,} 件 / {n_kyoku:,} 局 (平均 {len(V)/max(1,n_kyoku):.1f} 手/局)")

    # --- 定義 1: モンテカルロ -----------------------------------------
    within = _within_group_var(adv_mc, kyoku_key)
    total = adv_mc.var()
    print(f"\n[定義 1] A_mc = R - V(s)   平均 {adv_mc.mean():+.4f}  sd {adv_mc.std():.4f}")
    print(f"  全分散 {total:.4f} = 局内 {within:.4f} ({within/total:.1%})"
          f" + 局間 {total-within:.4f} ({1-within/total:.1%})")

    # --- 定義 2: 時序差分 ---------------------------------------------
    delta = _td_residual(V, R, seat_key, order)
    w_td = _within_group_var(delta, kyoku_key)
    t_td = delta.var()
    print(f"\n[定義 2] delta = V(s') - V(s)   平均 {delta.mean():+.4f}  sd {delta.std():.4f}")
    print(f"  全分散 {t_td:.4f} = 局内 {w_td:.4f} ({w_td/t_td:.1%})"
          f" + 局間 {t_td-w_td:.4f} ({1-w_td/t_td:.1%})")
    print("  (局内の割合が高いほど「手」を見ている。定義 2 はここが高いはず)")

    # --- 局内に層別した放銃検定 (本命) --------------------------------
    print("\n[検定] 同じ局の中で、待ちに刺さった打牌を見分けられるか")
    print("  局を跨ぐと『放銃した局は R が低い』だけで差が出るので、局内で測る")
    is_dis = (d["dtype"] == 0) & (d["act"] >= 0) & (d["act"] < 34)
    for name, sig in (("A_mc ", adv_mc), ("delta", delta)):
        res = _within_group_effect(sig, d["hit"], kyoku_key, is_dis)
        if res is None:
            print(f"  {name}: 局内に刺さり有り無し両方を含む局が足りず、測れません")
            continue
        diff, dz, npair = res
        eff = diff / max(sig.std(), 1e-12)      # 効果量 (信号の sd で正規化)
        print(f"  {name}: 局内差 {diff:+.4f}  効果量 {eff:+.3f}  z = {dz:+.2f}  "
              f"({npair:,} 局)  -> {_verdict(eff, dz)}")
    print("  判定は 効果量 |d|>0.1 かつ z<-4 かつ 符号が負、の 3 つを同時に満たすとき")

    sigma = adv_mc.std()
    print(f"\nsd={sigma:.3f} から逆算した beta の目安:")
    for target in (0.1, 0.3, 0.5, 0.8):
        print(f"  実効サンプル {target:.0%} -> beta {beta_for_target_ess(sigma, target):.2f}")
    print("=" * 70)


def _verdict(eff: float, z: float) -> str:
    """3 つを同時に満たすときだけ「使える」と言う。

    【なぜ z>2 では駄目だったか — 偽陽性を実際に踏んだ】
    完全な乱数で作った偽データに対して delta が z=-2.03 を出し、
    当初の |z|>2 という判定では「手を見分けている」と表示された。
    乱数でも 5% は 2 を越えるうえ、A_mc と delta で 2 回検定している。
    「RL に投資するか」を決める判定材料としては緩すぎる。

    さらに z は標本数で幾らでも大きくなる。本番は数十万〜数百万件あるので、
    z が大きいことは「差がゼロでない」以上の意味を持たない。
    **重みに実際の区別を作れるほど差が大きいか** は効果量でしか見えない。
    A_mc の sd は約 0.6〜1.0 なので、効果量 0.1 は局内で sd の 1 割ぶん
    動くということ。これを下回ると AWR の重みはほぼ平らになる。

    符号も要る。刺さった手は **負** でなければならない。
    向きが逆の信号は、小さい lambda や AWR に食わせると間違いを速く学ぶだけ。
    """
    if z >= 0 or eff >= 0:
        return "向きが逆 (使ってはいけない)"
    if abs(eff) < 0.1:
        return f"差はあるが小さすぎる (効果量 {abs(eff):.3f} < 0.1)"
    if z > -4.0:
        return "有意水準に届かない"
    return "手を見分けている"


def _within_group_var(x: np.ndarray, gid: np.ndarray) -> float:
    """群内分散 (群の大きさで重み付けした平均)。全分散から引けば群間分散。"""
    order = np.argsort(gid, kind="stable")
    xs, gs = x[order], gid[order]
    bounds = np.flatnonzero(np.diff(gs)) + 1
    acc = 0.0
    for part in np.split(xs, bounds):
        if len(part) > 1:
            acc += part.var() * len(part)
    return acc / len(x)


def _td_residual(V: np.ndarray, R: np.ndarray, seat_key: np.ndarray,
                 order: np.ndarray) -> np.ndarray:
    """delta_t = V(s_{t+1}) - V(s_t)、その打ち手の最後の決定だけ R - V(s_T)。

    同じ (局, 打ち手) の中で step 順に繋ぐ。局を跨いで繋いではいけない
    (跨ぐと配牌のリセットを「この 1 手の効果」として数えてしまう)。
    """
    delta = np.empty_like(V)
    ks = seat_key[order]
    last_of_seat = np.append(np.diff(ks) != 0, True)   # その席の最後の決定か
    idx = order
    nxt = np.roll(idx, -1)
    delta[idx] = np.where(last_of_seat, R[idx] - V[idx], V[nxt] - V[idx])
    return delta


def _within_group_effect(sig: np.ndarray, hit: np.ndarray, gid: np.ndarray,
                         mask: np.ndarray):
    """局内で「刺さった手」と「刺さらぬ手」の signal 差を測る。

    局ごとに両方が存在する場合だけ差を取り、局を跨いだ違い (放銃局は R が低い)
    を完全に相殺する。残った差は 1 手に帰属する信号としか解釈できない。
    """
    s, h, g = sig[mask], hit[mask], gid[mask]
    order = np.argsort(g, kind="stable")
    s, h, g = s[order], h[order], g[order]
    diffs = []
    for part_s, part_h in zip(np.split(s, np.flatnonzero(np.diff(g)) + 1),
                              np.split(h, np.flatnonzero(np.diff(g)) + 1)):
        if part_h.any() and (~part_h).any():
            diffs.append(part_s[part_h].mean() - part_s[~part_h].mean())
    if len(diffs) < 30:
        return None
    diffs = np.asarray(diffs)
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    return float(diffs.mean()), float(diffs.mean() / max(se, 1e-12)), len(diffs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v3")
    ap.add_argument("--init", default=SL_INIT, help="初期重み (SL の凍結ベースライン)")
    ap.add_argument("--beta", type=float, default=1.2,
                    help="AWR の温度。sd~1.0 なら 1.2 で実効サンプル約 50%%")
    ap.add_argument("--reward-mix", type=float, default=0.5,
                    help="R = mix*局収支 + (1-mix)*順位点。"
                         "**beta と独立ではない** — 下の注意を読むこと")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--accumulation-steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5,
                    help="SL より 1 桁小さく取る。既に良い初期値からの微調整なので")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--log-interval", type=int, default=200)
    ap.add_argument("--save-interval", type=int, default=2000)
    ap.add_argument("--aux-weight", type=float, default=1.0,
                    help="補助頭 (value/tenpai/waits) の SL 損失の重み。0 で方策だけ")
    ap.add_argument("--kl-coef", type=float, default=0.0,
                    help="SL への KL 錨。0 で無効")
    ap.add_argument("--value-baseline", choices=["frozen", "online"], default="frozen",
                    help="V(s) を凍結ベースラインから取るか、学習中のモデルから取るか")
    ap.add_argument("--seed", type=int, default=20260824)
    ap.add_argument("--device", choices=["auto", "cpu", "dml"], default="auto",
                    help="cpu を選べば SL の走行中でも VRAM を奪わずに診断できる")
    ap.add_argument("--advantage", choices=["mc", "delta"], default="mc",
                    help="mc = R - V(s) (既定)。delta = V(s') - V(s)。"
                         "delta は診断で効果量が 4 倍 (-2.648 対 -0.663) だが、"
                         "時系列が要るので precompute_delta.py での事前計算が前提")
    ap.add_argument("--delta-file", default="delta_train.npy",
                    help="--advantage delta のときに読む事前計算済みの配列")
    ap.add_argument("--diagnose", action="store_true",
                    help="学習せず、優位性の帰属だけを測って終わる")
    ap.add_argument("--n", type=int, default=50000, help="--diagnose で見る件数")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "dml":
        device = torch_directml.device()
    else:
        device = (torch_directml.device() if torch_directml.is_available()
                  else torch.device("cpu"))
    print(f"デバイス: {device}")

    if not os.path.exists(args.init):
        print(f"初期重み {args.init} がありません。SL を先に走らせてください")
        return 1

    if args.diagnose:
        diagnose(args, device)
        return 0

    sl_weights = load_sl_weights(args.init)
    net = build_net(device, sl_weights)
    net.train()

    # 優位性の基準。既定は凍結。学習中のモデルから取ると A が学習と一緒に動き、
    # beta の掃引が「A の分布の変化」と混ざって単変数の対照にならない。
    # delta は事前計算済みなので、凍結ベースラインの前向きは要らない。
    # 毎ステップ 1 回まるごと省けるので学習は倍近く速くなる。
    baseline = None
    if args.value_baseline == "frozen" and args.advantage == "mc":
        baseline = build_net(device, sl_weights).eval()
        for p in baseline.parameters():
            p.requires_grad_(False)

    # KL 錨も凍結 SL を基準にする (PPO 側と同じ考え方)
    anchor = baseline
    if args.kl_coef > 0 and anchor is None:
        anchor = build_net(device, sl_weights).eval()
        for p in anchor.parameters():
            p.requires_grad_(False)

    ds = MahjongSupervisedDataset(os.path.join(args.data, "train_dataset.h5"),
                                  is_train=True, seed=args.seed)
    delta_arr = None
    if args.advantage == "delta":
        if not os.path.exists(args.delta_file):
            raise SystemExit(
                f"{args.delta_file} がありません。先に precompute_delta.py を実行してください")
        delta_arr = np.load(args.delta_file)
        n_use = min(len(delta_arr), len(ds))
        print(f"delta を読み込みました: {args.delta_file}  {len(delta_arr):,} 件 "
              f"(使うのは先頭 {n_use:,} 件)")
        print(f"  delta: 平均 {delta_arr.mean():+.4f}  sd {delta_arr.std():.4f}")
        ds = IndexedSubset(ds, n_use)
    sampler = ResumableRandomSampler(len(ds), seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0, drop_last=True)
    print(f"データ {len(ds):,} 件  1 epoch = {len(loader):,} バッチ")
    # 【修正 2026-08-27】以前は常に sd=1.0 を仮定して表示していた。
    # 本物のデータでは A_mc の sd は 0.557、delta は 0.156 なので、
    # 表示が実測と大きくずれて誤解を招いていた (beta=0.67 で
    # 「10.8%」と出るが実測は 48.8%)。分かる場合は実測 sd を使う。
    _sd = float(delta_arr.std()) if delta_arr is not None else None
    if _sd is not None:
        print(f"beta={args.beta} -> 実効サンプルの見込み "
              f"{predicted_ess(_sd, args.beta):.1%} (実測 sd={_sd:.3f})")
    else:
        print(f"beta={args.beta} -> 実効サンプルの見込み "
              f"{predicted_ess(1.0, args.beta):.1%} (sd=1.0 の仮定。"
              f"A_mc の実測 sd は 0.557 なので実際はもっと高く出る)")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)

    header = ["step", "loss", "awr_loss", "aux_loss", "kl",
              "awr_ess", "awr_w_max", "awr_adv_mean", "awr_adv_sd",
              "awr_clip_frac", "samples_per_s"]
    new_hist = not os.path.exists(HISTORY)
    hist = open(HISTORY, "a", newline="", encoding="utf-8")
    writer = csv.writer(hist)
    if new_hist:
        writer.writerow(header)

    step = 0
    acc = {k: 0.0 for k in ("loss", "awr", "aux", "kl", "ess", "wmax",
                            "amean", "asd", "clip")}
    acc_n = 0
    t0 = time.time()
    opt.zero_grad()
    pbar = tqdm(loader, desc="AWR", leave=False)

    for batch in pbar:
        s2d = batch["state_2d"].to(device).float()
        cv = batch["cond_vec"].to(device).float()
        sq = batch["seq_hist"].to(device)
        act = batch["target_action"].to(device)
        legal = batch["legal_mask"].to(device).float()

        logits, value, tenpai, danger, waits = net(s2d, cv, sq, rl_mode=False)

        r = rewards_from_batch(batch, args.reward_mix, device)
        with torch.no_grad():
            if delta_arr is not None:
                # delta_t = V(s') - V(s)。局の最後だけ R - V(s_T)。
                # 事前計算してあるので索引で引くだけ。
                _idx = batch["sample_index"].numpy()
                adv = torch.from_numpy(delta_arr[_idx]).to(device).float()
            elif baseline is not None:
                _, v_ref, _, _, _ = baseline(s2d, cv, sq, rl_mode=False)
                adv = r - v_ref.squeeze(-1).float()
            else:
                adv = r - value.squeeze(-1).float()

        awr_loss, stats = awr_policy_loss(logits, legal, act, adv, args.beta)

        # 補助頭は通常の SL 損失のまま。ここまで重み付けすると表現が崩れる。
        aux = torch.zeros((), device=device)
        if args.aux_weight > 0:
            aux = (F.mse_loss(value.squeeze(-1).float(), r)
                   + F.binary_cross_entropy_with_logits(
                       tenpai.float(), batch["target_tenpai"].to(device).float())
                   + F.binary_cross_entropy_with_logits(
                       waits.float(), batch["target_waits"].to(device).float(),
                       pos_weight=torch.tensor(20.0, device=device)))

        kl = torch.zeros((), device=device)
        if args.kl_coef > 0:
            with torch.no_grad():
                ref_logits, _, _, _, _ = anchor(s2d, cv, sq, rl_mode=False)
            m = (1.0 - legal) * -1e9
            kl = F.kl_div(F.log_softmax(logits + m, -1),
                          F.log_softmax(ref_logits + m, -1),
                          log_target=True, reduction="batchmean")
            if step == 0:
                # 【計器】dropout 由来の下駄を 1 回だけ測る。
                # dropout_p=0.30 は学習時だけ効き、錨は eval なので、
                # **重みが完全に同一でも KL はゼロにならない**。実測 0.32。
                # これを知らずに KL の絶対値を「方策がどれだけ離れたか」と
                # 読むと間違える (PPO 側で記録していた kl 0.155〜0.251 も
                # この下駄と同じ桁で、大半がノイズだった可能性が高い)。
                # 以後の KL はこの値を基準に増減で読むこと。
                net.eval()
                with torch.no_grad():
                    l_eval, _, _, _, _ = net(s2d, cv, sq, rl_mode=False)
                net.train()
                floor = float(F.kl_div(F.log_softmax(logits.detach() + m, -1),
                                       F.log_softmax(l_eval + m, -1),
                                       log_target=True, reduction="batchmean"))
                print(f"KL の dropout 由来の下駄 = {floor:.4f} "
                      f"(重みが同一でもこれだけ出る。以後は増減で読む)")

        total = awr_loss + args.aux_weight * aux + args.kl_coef * kl
        (total / args.accumulation_steps).backward()

        step += 1
        if step % args.accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            opt.step()
            opt.zero_grad()

        acc["loss"] += float(total); acc["awr"] += float(awr_loss)
        acc["aux"] += float(aux); acc["kl"] += float(kl)
        acc["ess"] += stats["awr_ess"]; acc["wmax"] += stats["awr_w_max"]
        acc["amean"] += stats["awr_adv_mean"]; acc["asd"] += stats["awr_adv_sd"]
        acc["clip"] += stats["awr_clip_frac"]
        acc_n += 1

        if step % args.log_interval == 0:
            n = max(1, acc_n)
            sps = args.log_interval * args.batch_size / max(1e-9, time.time() - t0)
            writer.writerow([step] + [f"{acc[k]/n:.5f}" for k in
                                      ("loss", "awr", "aux", "kl", "ess",
                                       "wmax", "amean", "asd", "clip")]
                            + [f"{sps:.0f}"])
            hist.flush()
            # 実効サンプル数が一等指標。損失は正規化のせいで beta が変わっても
            # 似た値になるので、beta の良し悪しは読めない。
            pbar.set_postfix_str(
                f"ess={acc['ess']/n:.1%} adv_sd={acc['asd']/n:.2f} "
                f"kl={acc['kl']/n:.4f}")
            acc = {k: 0.0 for k in acc}
            acc_n = 0
            t0 = time.time()

        if step % args.save_interval == 0:
            atomic_save(net.state_dict(), OUT)
            atomic_save({"step": step, "model": net.state_dict(),
                         "optimizer": opt.state_dict(), "beta": args.beta}, STATE)

        if step >= args.max_steps:
            break

    pbar.close()
    hist.close()
    atomic_save(net.state_dict(), OUT)
    print(f"\n{step:,} ステップで終了。{OUT} に保存しました")
    print("強さの判定は必ず 600 半荘の平均順位で行うこと "
          "(SE = 0.0456)。学習内の指標は自己対局で一致して騙してくる。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
