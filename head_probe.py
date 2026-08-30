"""第十三段 その 2: **凍結した trunk の上で danger 頭だけを取り替えて precision@1 を測る。**

【この段が答える問い 2026-08-30】
第四十一章で「precision@1 を 0.169 -> 0.30 に上げれば順位 -0.037」と分かった。
分かっていないのは **precision を上げられるのか** の方である。
第二十九章の改造 (1x1 conv の逐牌頭ほか) が本当に効くのかを、
152 時間の全体再学習を始める前に、**円盤に置いた特徴だけで数分で** 確かめる。

【variant の一覧と、それぞれが切り分けるもの】
  O  今の aux_danger の重みをそのまま     基準。0.1692 が再現しなければ配管が壊れている
  W  今の aux_waits の重みをそのまま      **ただ**。waits 頭は pos_weight=20 で学習されて
                                          いる (danger は重み無し)。もし W > O なら
                                          「修正に使う頭を waits に変えるだけ」で無料で上がる
  A  同じ形の MLP を白紙から              対照。B〜D の改善が「形」なのか
                                          「300k で焼き直しただけ」なのかを切り分ける
  E  A と同じ形で pos_weight=20           損失の重み付けだけの効果。第二十九章の 2 番と同種で、
                                          効くならこれもほぼ無料
  B  Conv2d(256, 3, 1x1) を特徴地図に     第二十九章の 1 番そのもの。ただし系列情報を失う
  C  B + hidden からの大域条件            系列情報を保った公平版の 1 番
  D  3x3 conv を 2 段重ねた大きい頭       **凍結 trunk の天井**。これでも上がらないなら
                                          限界は頭ではなく trunk の特徴の側にある

【肝心の対照は A】B が O より良くても、それが「1x1 conv だから」なのか
「300k のデータで頭だけ焼き直したから」なのかは A が無いと分からない。
第三十一章以来 4 回続けている失敗 (手製の細工が学習済みの信号に負ける) を
繰り返さないために、対照を必ず一緒に走らせる。

【A が O に届かなかったら】それは 300k という標本数が足りないという意味で、
その場合 B〜D の比較は A との差でしか読めない。表にはその判定も出す。

【選別と報告を分ける】val の 12,000 件を偶数番と奇数番に割り、
**偶数側で最良のエポックを選び、奇数側の数字を報告する**。
同じ集合で選んで同じ集合で報告すると、変体の数だけ楽観側に偏る。
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import (
    DirectMLSafeAdamW,
    SmartMahjongMultiTaskNet,
    directml_safe_bce_with_logits,
    directml_safe_weighted_bce,
)

POS_WEIGHT = 20.0          # supervised_trainer.py の waits と同じ値
WAITS_MEAN = 1.72          # precision_probe.py の実測


def pick_device() -> torch.device:
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def gather34(x4x9: torch.Tensor) -> torch.Tensor:
    """(B, 3, 4, 9) -> (B, 102)。

    feature_extractor.py は (256, 34) を (256, 36) にパディングしてから
    (256, 4, 9) に reshape している。よって牌 id i は平坦化して i 番目、
    末尾 2 マスは常にパディング。先頭 34 個を取れば元の並びに戻る。
    """
    b = x4x9.size(0)
    return x4x9.reshape(b, 3, 36)[:, :, :34].reshape(b, 102)


# ----------------------------------------------------------------------------- 頭たち
class MLPHead(nn.Module):
    """A / E: 今と同じ形。build_aux_mlp(1024, 102) の写し。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(inplace=True),
            nn.Linear(256, 102),
        )

    def forward(self, tmap, hidden):
        return self.net(hidden)


class ConvHead(nn.Module):
    """B: 第二十九章の 1 番。特徴地図に 1x1 conv を当てるだけ。系列情報は入らない。"""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(256, 3, kernel_size=1)

    def forward(self, tmap, hidden):
        return gather34(self.conv(tmap))


class ConvGlobalHead(nn.Module):
    """C: 1x1 conv に hidden からの大域条件を足した公平版。

    捨て牌履歴は cross_attention 経由で hidden にしか入っていないので、
    これを混ぜないと B は「形を変えた」だけでなく「情報を減らした」ことになる。
    """

    def __init__(self, gdim=64):
        super().__init__()
        self.g = nn.Linear(1024, gdim)
        self.conv = nn.Conv2d(256 + gdim, 3, kernel_size=1)

    def forward(self, tmap, hidden):
        g = self.g(hidden)[:, :, None, None].expand(-1, -1, 4, 9)
        return gather34(self.conv(torch.cat([tmap, g], dim=1)))


class BigConvHead(nn.Module):
    """D: 凍結 trunk の天井を測るための、わざと大きい頭。

    3x3 にしてあるのは、待ちの推定が近傍の形 (筋・嵌張・両面) に依るからで、
    1x1 では隣のマスを一切見られない。これでも precision が上がらなければ、
    足りないのは頭の表現力ではなく trunk の特徴そのものだと言える。
    """

    def __init__(self, gdim=64, width=128):
        super().__init__()
        self.g = nn.Linear(1024, gdim)
        self.body = nn.Sequential(
            nn.Conv2d(256 + gdim, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, 3, 1),
        )

    def forward(self, tmap, hidden):
        g = self.g(hidden)[:, :, None, None].expand(-1, -1, 4, 9)
        return gather34(self.body(torch.cat([tmap, g], dim=1)))


class FrozenHead(nn.Module):
    """O / W: 既存の重みをそのまま使う。学習はしない。"""

    def __init__(self, mlp):
        super().__init__()
        self.net = mlp

    def forward(self, tmap, hidden):
        return self.net(hidden)


# ----------------------------------------------------------------------------- 評価
def precision_table(logits: np.ndarray, waits: np.ndarray, ks=(1, 2, 3, 5, 8)):
    """precision@k と、その k での理論上限を返す。precision_probe.py と同じ定義。"""
    d = logits.reshape(-1, 3, 34).reshape(-1, 34)
    y = waits.reshape(-1, 3, 34).reshape(-1, 34) > 0
    m = y.any(axis=1)                      # その家が聴牌している所だけ
    d, y = d[m], y[m]
    nw = y.sum(axis=1)
    out = {}
    for k in ks:
        order = np.argsort(-d, axis=1)[:, :k]
        hit = np.take_along_axis(y, order, axis=1).sum(axis=1)
        cap = float(np.minimum(nw, k).mean() / k)
        out[k] = (float((hit / k).mean()), cap)
    return out, int(m.sum()), float(nw.mean())


def auc(logits: np.ndarray, waits: np.ndarray) -> float:
    """全マス平均の AUC。順位相関なので Mann-Whitney で速く出す。"""
    s = logits.reshape(-1)
    y = waits.reshape(-1) > 0
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = np.empty(len(s), dtype=np.float64)
    r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# ----------------------------------------------------------------------------- 学習
def train_head(head, tr, va_sel, device, cli, pos_weight=None):
    """円盤 (または記憶) に置いた特徴だけで頭を学習する。

    洗い替えは **塊単位** で行う。特徴地図は 1 件 18 KB あるので、
    完全な無作為並べ替えだと円盤の飛び読みで極端に遅くなる。
    塊の中で洗い、塊の順も洗えば混ざりは十分。
    """
    head.to(device).train()
    opt = (DirectMLSafeAdamW(head.parameters(), lr=cli.lr, weight_decay=1e-2)
           if device.type != "cpu" else
           torch.optim.AdamW(head.parameters(), lr=cli.lr, weight_decay=1e-2))
    tmap, hid, dng = tr["map"], tr["hidden"], tr["danger"]
    n = len(hid)
    chunk = cli.chunk
    steps_total = cli.epochs * math.ceil(n / cli.batch)
    step = 0
    rng = np.random.default_rng(cli.seed)
    best = (-1.0, -1, None)          # (選別側 precision@1, epoch, 重み)

    for ep in range(cli.epochs):
        starts = np.arange(0, n, chunk)
        rng.shuffle(starts)
        for s0 in starts:
            s1 = min(s0 + chunk, n)
            order = rng.permutation(s1 - s0)
            cm = torch.from_numpy(np.asarray(tmap[s0:s1])).to(torch.float32)
            ch = torch.from_numpy(np.asarray(hid[s0:s1])).to(torch.float32)
            cd = torch.from_numpy(np.asarray(dng[s0:s1])).to(torch.float32)
            for b0 in range(0, s1 - s0, cli.batch):
                sel = order[b0:b0 + cli.batch]
                x_m = cm[sel].to(device)
                x_h = ch[sel].to(device)
                y = cd[sel].to(device)
                logit = head(x_m, x_h).to(torch.float32)
                loss = (directml_safe_weighted_bce(logit, y, pos_weight)
                        if pos_weight else directml_safe_bce_with_logits(logit, y))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                # 余弦で 0 まで落とす。変体ごとに同じ予算にするため steps_total で割る
                for g in opt.param_groups:
                    g["lr"] = cli.lr * 0.5 * (1 + math.cos(math.pi * step / steps_total))
                opt.step()
                step += 1
        (tab_sel, _, _), _ = evaluate(head, va_sel, device)
        p1 = tab_sel[1][0]
        print(f"    epoch {ep+1}/{cli.epochs}  選別側 precision@1 {p1:.4f}", flush=True)
        if p1 > best[0]:
            best = (p1, ep, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    if best[2] is not None:
        head.load_state_dict(best[2])
    print(f"    -> 採用 epoch {best[1]+1} (選別側 {best[0]:.4f})")
    # 【なぜこの警告が要るか】D は「凍結 trunk の天井」を測る役なので、
    # 予算不足で伸び切っていないと **天井を低く見積もる** 方向に間違える。
    # 最終 epoch が最良だったなら、まだ上がる余地があったということ。
    not_converged = best[1] == cli.epochs - 1
    if not_converged:
        print(f"    ★ 最終 epoch が最良。まだ収束していない可能性がある "
              f"(--epochs を増やして確かめること)")
    return head, not_converged


@torch.no_grad()
def evaluate(head, part, device):
    head.eval()
    outs = []
    for s0 in range(0, len(part["hidden"]), 2048):
        s1 = min(s0 + 2048, len(part["hidden"]))
        x_m = torch.from_numpy(np.asarray(part["map"][s0:s1])).to(torch.float32).to(device)
        x_h = torch.from_numpy(np.asarray(part["hidden"][s0:s1])).to(torch.float32).to(device)
        outs.append(head(x_m, x_h).to(torch.float32).cpu().numpy())
    head.train()
    logits = np.concatenate(outs)
    return precision_table(logits, part["waits"]), auc(logits, part["waits"])


# ----------------------------------------------------------------------------- 本体
def load_cache(prefix, want_ram):
    """キャッシュを読む。**不完全なものはここで弾く。**

    cache_trunk_features.py は open_memmap で満額のファイルを先に確保するので、
    途中で落ちても _map.npy は正しい大きさで残る。中身は途中までしか埋まっていない。
    _idx.npy は最後の一行で書くので、これがあることが完走の証拠になる。
    無ければ **読まずに止める**。ゼロで埋まった特徴で学習しても数字は出てしまい、
    後から気付けない。
    """
    if not os.path.exists(f"{prefix}_idx.npy"):
        raise SystemExit(
            f"★ {prefix}_idx.npy が無い。{prefix} のキャッシュは完走していない。\n"
            f"  {prefix}_*.npy を消してから cache_trunk_features.py を走らせ直すこと。")
    mm = lambda s: np.load(f"{prefix}_{s}.npy", mmap_mode=None if want_ram else "r")
    d = {"map": mm("map"), "hidden": mm("hidden"),
         "danger": mm("danger"), "waits": mm("waits")}
    n_idx = len(np.load(f"{prefix}_idx.npy"))
    if len(d["hidden"]) != n_idx:
        raise SystemExit(f"★ {prefix}: 特徴 {len(d['hidden']):,} 件に対し "
                         f"索引 {n_idx:,} 件。食い違っている。")
    return d


def split_val(va):
    """偶数番 = 選別用、奇数番 = 報告用。決定的に割る。"""
    n = len(va["hidden"])
    ev, od = np.arange(0, n, 2), np.arange(1, n, 2)
    pick = lambda idx: {k: np.asarray(v[idx]) for k, v in va.items()}
    return pick(ev), pick(od)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", default="cache/tr")
    ap.add_argument("--val-cache", default="cache/va")
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--variants", default="O,W,A,E,B,C,D")
    ap.add_argument("--epochs-big", type=int, default=0,
                    help="D だけ別予算にする (0 なら --epochs と同じ)。天井を測る役なので欠訓させない")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20260830)
    ap.add_argument("--ram", choices=("auto", "yes", "no"), default="auto")
    cli = ap.parse_args()

    device = pick_device()
    torch.manual_seed(cli.seed)

    gb = os.path.getsize(f"{cli.train_cache}_map.npy") / 1024 ** 3
    want_ram = cli.ram == "yes" or (cli.ram == "auto" and gb < 8.0)
    print(f"デバイス {device} / 訓練の特徴地図 {gb:.2f} GB / 記憶に載せる: {want_ram}")

    tr = load_cache(cli.train_cache, want_ram)
    va = load_cache(cli.val_cache, True)
    va_sel, va_rep = split_val(va)
    print(f"訓練 {len(tr['hidden']):,} 件 / 検証 選別 {len(va_sel['hidden']):,}"
          f" 報告 {len(va_rep['hidden']):,}")

    payload = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    ref = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    ref.load_state_dict(state)
    ref.eval()

    builders = {
        "O": ("今の danger 頭 (基準)", lambda: FrozenHead(ref.aux_danger), None, False),
        "W": ("今の waits 頭 (無料)", lambda: FrozenHead(ref.aux_waits), None, False),
        "A": ("同形 MLP を白紙から (対照)", MLPHead, None, True),
        "E": ("同形 MLP + pos_weight=20", MLPHead, POS_WEIGHT, True),
        "B": ("Conv 1x1 (第29章の1番)", ConvHead, None, True),
        "C": ("Conv 1x1 + 大域条件", ConvGlobalHead, None, True),
        "D": ("3x3 conv 2 段 (天井)", BigConvHead, None, True),
    }

    rows = []
    for key in [v.strip() for v in cli.variants.split(",") if v.strip()]:
        name, build, pw, trainable = builders[key]
        print(f"\n=== {key}  {name} ===", flush=True)
        t0 = time.time()
        head = build()
        warn = False
        if trainable:
            import copy
            sub = copy.copy(cli)
            if key == "D" and cli.epochs_big:
                sub.epochs = cli.epochs_big
                print(f"    (天井を測る役なので epoch を {sub.epochs} に増やす)")
            head, warn = train_head(head, tr, va_sel, device, sub, pos_weight=pw)
        else:
            head.to(device)
        (tab, npos, nw), a = evaluate(head, va_rep, device)
        rows.append((key, name, tab, a, time.time() - t0, warn))
        print(f"    報告側 precision@1 {tab[1][0]:.4f} / AUC {a:.4f} "
              f"/ {time.time()-t0:.0f} 秒")
        if trainable:
            torch.save(head.state_dict(), f"head_{key}.pth")

    print()
    print("=" * 92)
    print(f"【第十三段】報告側 {len(va_rep['hidden']):,} 件 / 聴牌している (局面,家) {npos:,} "
          f"/ 待ち平均 {nw:.2f} 枚")
    print("=" * 92)
    print(f"  {'':2s} {'頭':28s} {'p@1':>7s} {'p@3':>7s} {'p@8':>7s} "
          f"{'p@1 上限比':>10s} {'AUC':>7s}")
    for key, name, tab, a, _, warn in rows:
        p1, c1 = tab[1]
        print(f"  {key:2s} {name:28s} {p1:7.4f} {tab[3][0]:7.4f} {tab[8][0]:7.4f} "
              f"{p1/c1:10.1%} {a:7.4f}{'  ★未収束' if warn else ''}")

    d = {k: t[1][0] for k, _, t, _, _, _ in rows}
    if any(w for *_, w in rows):
        print()
        print("  ★ 未収束の印が付いた変体は、予算を増やせばまだ上がる。")
        print("     特に D にこれが付いた場合、**天井を低く見積もっている**ので、")
        print("     『頭では上がらない』とは結論できない。--epochs を増やして測り直すこと。")
    print()
    print("  読み方:")
    if "O" in d:
        print(f"    O が 0.1692 から離れていたら配管の異常を疑う (実測 {d['O']:.4f})")
    if "A" in d and "O" in d:
        gap = d["A"] - d["O"]
        print(f"    A - O = {gap:+.4f}  ", end="")
        print("300k で O を再現できている。B〜D の比較は信用してよい"
              if gap > -0.01 else
              "★ 300k では O を再現できていない。B〜D は A との差でしか読めない")
    for k, label in (("B", "1x1 conv"), ("C", "1x1 conv + 大域"), ("D", "3x3 の天井")):
        if k in d and "A" in d:
            print(f"    {k} - A = {d[k]-d['A']:+.4f}  ({label} が形として効くか)")
    if "E" in d and "A" in d:
        print(f"    E - A = {d['E']-d['A']:+.4f}  (損失の重み付けだけの効果)")
    if "W" in d and "O" in d:
        print(f"    W - O = {d['W']-d['O']:+.4f}  (修正を waits 頭に替えるだけで得られる差)")
    print()
    print("  第四十一章の換算: precision@1 が +0.01 で平均順位 -0.0028 ぶん。")
    print("  ただし対局での確認が要る。この段は筛选であって判据ではない。")


if __name__ == "__main__":
    main()
