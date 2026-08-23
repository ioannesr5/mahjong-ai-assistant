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
    """
    score = batch["target_value"].to(device).float()
    final = batch["target_value_final"].to(device).float()
    return mix * score + (1.0 - mix) * final


@torch.no_grad()
def diagnose(args, device):
    """優位性が「手」を区別できているのか「局」までなのかを測る。

    同じ局の決定は R を共有するので、A の局内での差は V(s) の差だけから来る。
    局内分散が全分散に対してどれだけあるかが、AWR が手を区別できる余地そのもの。

    牌譜には局 id が無いので、target_score が同じ連続した並びを 1 つの局とみなす。
    val は shuffle しないので、この近似は素直に効く。
    """
    ds = MahjongSupervisedDataset(os.path.join(args.data, "val_dataset.h5"), is_train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    net = build_net(device, load_sl_weights(args.init)).eval()

    advs, keys = [], []
    seen = 0
    for batch in tqdm(loader, desc="診断", leave=False):
        s2d = batch["state_2d"].to(device).float()
        cv = batch["cond_vec"].to(device).float()
        sq = batch["seq_hist"].to(device)
        _, v, _, _, _ = net(s2d, cv, sq, rl_mode=False)
        r = rewards_from_batch(batch, args.reward_mix, device)
        advs.append((r - v.squeeze(-1).float()).cpu().numpy())
        # 局の代理キー: 局収支と順位点の組
        keys.append(np.stack([batch["target_value"].numpy(),
                              batch["target_value_final"].numpy()], 1))
        seen += len(r)
        if seen >= args.n:
            break

    adv = np.concatenate(advs).astype(np.float64)
    key = np.concatenate(keys)
    # 同じ (局収支, 順位点) の連続を 1 局とみなす
    change = np.any(key[1:] != key[:-1], axis=1)
    gid = np.concatenate([[0], np.cumsum(change)])

    total_var = adv.var()
    within = 0.0
    for g in np.unique(gid):
        m = gid == g
        if m.sum() > 1:
            within += adv[m].var() * m.sum()
    within /= len(adv)
    between = total_var - within
    sigma = adv.std()

    print("\n" + "=" * 68)
    print(f"優位性 A: 平均 {adv.mean():+.4f}  sd {sigma:.4f}  ({len(adv):,} 件)")
    print(f"  代理局数 {len(np.unique(gid)):,}  平均 {len(adv)/len(np.unique(gid)):.1f} 手/局")
    print(f"  全分散   {total_var:.4f}")
    print(f"  局内分散 {within:.4f}  ({within/total_var:.1%})  <- 手を区別できる余地")
    print(f"  局間分散 {between:.4f}  ({between/total_var:.1%})  <- 局しか区別しない分")
    if within / total_var < 0.05:
        print("  -> 局内がほぼ 0。AWR は手ではなく局しか区別できない。ここが上限。")
    else:
        print("  -> 局内に実質的な分散がある。手ごとの重み付けに意味がある。")
    print(f"\nsd={sigma:.3f} から逆算した beta の目安:")
    for target in (0.1, 0.3, 0.5, 0.8):
        print(f"  実効サンプル {target:.0%} -> beta {beta_for_target_ess(sigma, target):.2f}")
    print("=" * 68)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v3")
    ap.add_argument("--init", default=SL_INIT, help="初期重み (SL の凍結ベースライン)")
    ap.add_argument("--beta", type=float, default=1.2,
                    help="AWR の温度。sd~1.0 なら 1.2 で実効サンプル約 50%%")
    ap.add_argument("--reward-mix", type=float, default=0.5,
                    help="R = mix*局収支 + (1-mix)*順位点")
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
    ap.add_argument("--diagnose", action="store_true",
                    help="学習せず、優位性の帰属だけを測って終わる")
    ap.add_argument("--n", type=int, default=50000, help="--diagnose で見る件数")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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
    baseline = None
    if args.value_baseline == "frozen":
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
    sampler = ResumableRandomSampler(len(ds), seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler,
                        num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0, drop_last=True)
    print(f"データ {len(ds):,} 件  1 epoch = {len(loader):,} バッチ")
    print(f"beta={args.beta} -> 実効サンプルの見込み "
          f"{predicted_ess(1.0, args.beta):.1%} (sd=1.0 を仮定)")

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
            if baseline is not None:
                _, v_ref, _, _, _ = baseline(s2d, cv, sq, rl_mode=False)
            else:
                v_ref = value
            adv = r - v_ref.squeeze(-1).float()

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
