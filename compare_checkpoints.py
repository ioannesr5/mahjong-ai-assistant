"""2 つのチェックポイントを **同じ検証行** で突き合わせ、McNemar で差を測る。

【なぜ各実行の val 精度を並べるだけでは駄目か】
学習中に出る val 精度は 30,000 件の非対の推定で、SE は約 0.0024。
第十七段で見たいのは 0.002 の桁の差なので、それでは判定できない。
同じ行に対する 2 つの答えを対にして、**食い違った対だけ**を数えれば
SE は 1/4 以下になる。第四十四章で対称化の +0.0028 を z=4.33 で拾えたのと同じ仕掛け。

【第四十四章の教訓】20,000 件では +0.0019 が z=1.72 で「有意でない」だった。
件数を 80,000 に増やしたら有意になり、推定値も大きくなった。
「測れない」と「無い」は別物なので、**必要な件数を先に見積もってから**回すこと。

使い方:
  python compare_checkpoints.py --ckpt-a sl_baseline_frozen_rep_small.pth \\
                                --ckpt-b sl_baseline_frozen_rep_big.pth \\
                                --label-a "小さい池 2.4 周" --label-b "大きい池 0.4 周" \\
                                --data data_v4/val_dataset.h5 --n 1000000
"""

from __future__ import annotations

import argparse
from math import erfc, sqrt

import numpy as np
import torch

from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset

LABELS = ("打牌", "応答", "立直")


def pick_device() -> torch.device:
    try:
        import torch_directml

        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def load_model(path: str, device: torch.device, **kw) -> SmartMahjongMultiTaskNet:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload.get("model_state_dict", payload.get("model", payload))
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **kw)
    # strict=True のまま読む。構成の旗がずれていたら **黙って一部を捨てる**のではなく
    # ここで落ちてほしい (CLAUDE.md 第三条: 検証は間違いが出る所まで届かせる)。
    model.load_state_dict(sd)
    model.eval().to(device)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--value-classes", type=int, default=1)
    ap.add_argument("--spatial-heads", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.30)
    ap.add_argument("--effect", type=float, default=0.002,
                    help="事前に決めた効果量のしきい値 (打牌精度)")
    cli = ap.parse_args()

    device = pick_device()
    kw = dict(value_classes=cli.value_classes, spatial_heads=cli.spatial_heads,
              dropout_p=cli.dropout)
    ma = load_model(cli.ckpt_a, device, **kw)
    mb = load_model(cli.ckpt_b, device, **kw)

    ds = MahjongSupervisedDataset(cli.data, is_train=False)
    n = min(cli.n, len(ds))
    # 等間隔に取る。val は対局単位でシャッフル済みなので偏らない。
    idxs = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    print(f"デバイス {device} / {n:,} 件 / {cli.data}")
    print(f"  A = {cli.label_a}  ({cli.ckpt_a})")
    print(f"  B = {cli.label_b}  ({cli.ckpt_b})")

    cnt = np.zeros(3, dtype=np.int64)
    hit_a = np.zeros(3, dtype=np.int64)
    hit_b = np.zeros(3, dtype=np.int64)
    # McNemar の分子: 食い違った対のうち、どちらが正解だったか
    only_b = np.zeros(3, dtype=np.int64)   # B だけ正解
    only_a = np.zeros(3, dtype=np.int64)   # A だけ正解

    for s in range(0, n, cli.batch):
        chunk = [ds[int(i)] for i in idxs[s:s + cli.batch]]
        st = torch.stack([x["state_2d"] for x in chunk]).to(device)
        cv = torch.stack([x["cond_vec"] for x in chunk]).to(device)
        sq = torch.stack([x["seq_hist"] for x in chunk]).to(device)
        lg = torch.stack([x["legal_mask"] for x in chunk])
        tgt = torch.stack([x["target_action"] for x in chunk]).numpy()
        dec = torch.stack([x["decision_type"] for x in chunk]).numpy()

        with torch.no_grad():
            pa = ma(st, cv, sq)[0].cpu()
            pb = mb(st, cv, sq)[0].cpu()
        aa = (pa + (1 - lg) * -1e9).argmax(-1).numpy()
        ab = (pb + (1 - lg) * -1e9).argmax(-1).numpy()

        ok_a, ok_b = aa == tgt, ab == tgt
        for d in (0, 1, 2):
            m = dec == d
            cnt[d] += int(m.sum())
            hit_a[d] += int(ok_a[m].sum())
            hit_b[d] += int(ok_b[m].sum())
            only_b[d] += int((ok_b & ~ok_a & m).sum())
            only_a[d] += int((ok_a & ~ok_b & m).sum())

        if s % (cli.batch * 100) == 0:
            print(f"  {s:,}/{n:,}", flush=True)

    print()
    print("=" * 78)
    print("【精度】")
    print("=" * 78)
    print(f"  {'決定':6s} {'件数':>10s} {'A':>9s} {'B':>9s} {'B-A':>9s}")
    for d in (0, 1, 2):
        if cnt[d] == 0:
            continue
        a, b = hit_a[d] / cnt[d], hit_b[d] / cnt[d]
        print(f"  {LABELS[d]:6s} {cnt[d]:10,} {a:9.4f} {b:9.4f} {b-a:+9.4f}")
    ta, tb = hit_a.sum() / cnt.sum(), hit_b.sum() / cnt.sum()
    print(f"  {'全体':6s} {cnt.sum():10,} {ta:9.4f} {tb:9.4f} {tb-ta:+9.4f}")

    print()
    print("=" * 78)
    print("【McNemar — 食い違った対だけを数える】")
    print("=" * 78)
    print(f"  {'決定':6s} {'B だけ正解':>10s} {'A だけ正解':>10s} {'食違い計':>9s} "
          f"{'B-A':>9s} {'SE':>8s} {'z':>7s} {'両側 p':>9s}")
    res = {}
    for d in (0, 1, 2):
        b_, c_ = int(only_b[d]), int(only_a[d])
        nd = b_ + c_
        if nd == 0 or cnt[d] == 0:
            continue
        diff = (b_ - c_) / cnt[d]
        se = sqrt(nd) / cnt[d]
        z = (b_ - c_) / sqrt(nd)
        p = erfc(abs(z) / sqrt(2))
        res[d] = (diff, se, z, p)
        print(f"  {LABELS[d]:6s} {b_:10,} {c_:10,} {nd:9,} "
              f"{diff:+9.4f} {se:8.4f} {z:7.2f} {p:9.2e}")

    if 0 not in res:
        # 2 つが完全に同じ答えを返した場合 (同一チェックポイントの自検など)。
        # 異常ではないので、差 0 として扱う。
        print("  (打牌で食い違った対が 1 つも無い = 2 つは同じ答えを返している)")
        res[0] = (0.0, 0.0, 0.0, 1.0)
    diff, se, z, p = res[0]
    print()
    print("=" * 78)
    print("【判定 — 走らせる前に決めた規則】")
    print("=" * 78)
    print(f"  打牌精度の差 B - A = {diff:+.4f} ± {se:.4f}  (z={z:.2f}, 両側 p={p:.2e})")
    print(f"  事前のしきい値: |差| >= {cli.effect:.3f} かつ p < 0.01")
    print()
    if p < 0.01 and diff >= cli.effect:
        print("  -> 池を大きくすると効く。data_v5 (2019-2024) を作って再学習に使う。")
    elif p < 0.01 and diff <= -cli.effect:
        print("  -> 池を大きくすると **悪くなる**。想定外。原因を調べるまで v5 は作らない。")
    else:
        hi = abs(diff) + 2.576 * se
        print(f"  -> しきい値を超えない。99% 上限は |差| < {hi:.4f}。")
        if hi < cli.effect:
            print(f"     上限がしきい値 {cli.effect:.3f} を下回るので、これは "
                  f"『測れない』ではなく『{cli.effect:.3f} ほどの効果は無い』。")
            print("     -> data_v4 (2024 のみ) で再学習に進む。")
        else:
            print(f"     ただし上限 {hi:.4f} はしきい値を超えているので、"
                  f"検出力が足りない。件数を増やすこと。")


if __name__ == "__main__":
    main()
