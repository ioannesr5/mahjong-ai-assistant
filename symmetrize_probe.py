"""第二十九章 第 6 項の **収益上界** を測る: 出力を花色置換で対称化したら精度は上がるか。

【なぜこれで上界が測れるか 2026-08-31】
花色置換に厳密に等変なモデルは、**定義により** 6 通りの置換すべてに対して
同じ出力を返す。つまり「6 通りを平均した出力」と一致する。
逆に言えば、今のモデルを対称化して得られる精度の伸びは、
**構造を等変にしたときに手に入るはずの分の見積もり** になる。

equivariance_probe.py の実測では top-1 の一致は 95.6% で、
対称性はおおむね学べているが完全ではなかった。その 4.4% が
精度の損になっているのか、それとも単に等価な選択肢の間で揺れているだけなのかは、
**正解ラベルと突き合わせないと分からない**。ここでそれを見る。

【副産物】もし伸びるなら、対称化そのものが即使える改善になる
(推論 6 倍の代償はあるが、評価では問題にならない)。

【換算】第二十二章: 打牌精度 +0.001 ≒ 平均順位 -0.014。
ただし対局での確認が要る。この段は筛选。
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset
from equivariance_probe import permute_batch, unpermute_policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    cli = ap.parse_args()

    payload = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    sd = payload.get("model_state_dict", payload.get("model", payload))
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    model.load_state_dict(sd)
    model.eval()
    try:
        import torch_directml
        device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
    except Exception:
        device = torch.device("cpu")
    model.to(device)

    ds = MahjongSupervisedDataset(cli.data, is_train=False)
    n = min(cli.n, len(ds))
    idxs = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    perms = [np.array(p) for p in itertools.permutations(range(3))]
    print(f"デバイス {device} / {n:,} 件 / 置換 {len(perms)} 通り")

    # 決定種別ごとに数える。打牌 (0) が第二十二章の換算が効く相手。
    hit_plain = np.zeros(3, dtype=np.int64)
    hit_sym = np.zeros(3, dtype=np.int64)
    cnt = np.zeros(3, dtype=np.int64)
    # 対称化で答えが変わった件数 (変わった中でどちらが正しかったか)。
    # 【McNemar を決定種別ごとに取る理由 2026-08-31】
    # 一致率の差だけ見ると検出力が分からない。20,000 件での最初の実測は
    # 打牌 +0.0019 (順位に直すと -0.026 で、確認済みのどの改善より大きい) だったが、
    # 変わった 463 件の内訳は 250 対 213 で z=1.72、**有意ではなかった**。
    # 対の検定の分子は「食い違った対」だけなので、そこを数えないと
    # 小標本の印象を結論にしてしまう。
    flip_to_right = flip_to_wrong = 0
    flip_r = np.zeros(3, dtype=np.int64)
    flip_w = np.zeros(3, dtype=np.int64)

    for s in range(0, n, cli.batch):
        b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
        st = torch.stack([x["state_2d"] for x in b])
        cv = torch.stack([x["cond_vec"] for x in b])
        sq = torch.stack([x["seq_hist"] for x in b])
        lg = torch.stack([x["legal_mask"] for x in b])
        tgt = torch.stack([x["target_action"] for x in b])
        dec = torch.stack([x["decision_type"] for x in b]).numpy()

        probs = torch.zeros(len(b), 54)
        plain = None
        with torch.no_grad():
            for perm in perms:
                if (perm == np.arange(3)).all():
                    p = model(st.to(device), cv.to(device), sq.to(device))[0].cpu()
                    plain = p
                else:
                    st2, lg2, sq2, fwd, inv = permute_batch(st, lg, sq, perm)
                    p = model(st2.to(device), cv.to(device), sq2.to(device))[0].cpu()
                    p = unpermute_policy(p, fwd.numpy(), inv)
                probs += F.softmax(p + (1 - lg) * -1e9, dim=-1)
        probs /= len(perms)

        a_plain = (plain + (1 - lg) * -1e9).argmax(-1).numpy()
        a_sym = probs.argmax(-1).numpy()
        t = tgt.numpy()
        for d in (0, 1, 2):
            m = dec == d
            cnt[d] += int(m.sum())
            hit_plain[d] += int((a_plain[m] == t[m]).sum())
            hit_sym[d] += int((a_sym[m] == t[m]).sum())
        changed = a_plain != a_sym
        flip_to_right += int(((a_sym == t) & changed).sum())
        flip_to_wrong += int(((a_plain == t) & changed).sum())
        for d in (0, 1, 2):
            m = (dec == d) & changed
            flip_r[d] += int(((a_sym == t) & m).sum())
            flip_w[d] += int(((a_plain == t) & m).sum())
        if s % (cli.batch * 20) == 0:
            print(f"  {s:,}/{n:,}", flush=True)

    print()
    print("=" * 74)
    print("【花色置換で対称化したときの精度】")
    print("=" * 74)
    labels = ("打牌", "応答", "立直")
    print(f"  {'決定':6s} {'件数':>8s} {'そのまま':>9s} {'対称化':>9s} {'差':>9s}")
    for d in (0, 1, 2):
        if cnt[d] == 0:
            continue
        a, b_ = hit_plain[d] / cnt[d], hit_sym[d] / cnt[d]
        print(f"  {labels[d]:6s} {cnt[d]:8,} {a:9.4f} {b_:9.4f} {b_-a:+9.4f}")
    tot_a = hit_plain.sum() / cnt.sum()
    tot_b = hit_sym.sum() / cnt.sum()
    print(f"  {'全体':6s} {cnt.sum():8,} {tot_a:9.4f} {tot_b:9.4f} {tot_b-tot_a:+9.4f}")

    d0 = hit_sym[0] / cnt[0] - hit_plain[0] / cnt[0]
    print()
    print("=" * 74)
    print("【McNemar 検定 — 食い違った対だけを数える】")
    print("=" * 74)
    print(f"  {'決定':6s} {'正解に':>7s} {'不正解に':>8s} {'食違い計':>8s} {'z':>7s} {'両側 p':>9s}")
    from math import erfc, sqrt
    for d in (0, 1, 2):
        b_, c_ = int(flip_r[d]), int(flip_w[d])
        nd = b_ + c_
        z = (b_ - c_) / sqrt(nd) if nd else 0.0
        p = erfc(abs(z) / sqrt(2)) if nd else 1.0
        print(f"  {labels[d]:6s} {b_:7,} {c_:8,} {nd:8,} {z:7.2f} {p:9.4f}")
    nb, nc = flip_to_right, flip_to_wrong
    z_all = (nb - nc) / sqrt(nb + nc) if nb + nc else 0.0
    p_all = erfc(abs(z_all) / sqrt(2)) if nb + nc else 1.0
    print(f"  {'全体':6s} {nb:7,} {nc:8,} {nb+nc:8,} {z_all:7.2f} {p_all:9.4f}")
    print()
    print("  【第 6 項をどう判断するか】")
    print(f"    第二十二章の換算: 打牌精度 {d0:+.4f} ≒ 平均順位 {d0/0.001*-0.014:+.4f}")
    if d0 < 0.0005:
        print("    -> 対称化しても精度はほぼ動かない。")
        print("       95.6% の不一致は **等価な選択肢の間の揺れ** であって、")
        print("       精度の損ではなかった。**第 6 項の前提は成り立たない。**")
    elif d0 < 0.002:
        print("    -> 小さいが正の伸び。等変化の上界としては控えめ。")
        print("       1 週間の工期に見合うかは、この値を順位に換算して判断する。")
    else:
        print("    -> 明確な伸び。等変化には実体がある。")
        print("       ただし対称化そのもの (推論 6 倍) で取れる分でもある点に注意。")


if __name__ == "__main__":
    main()
