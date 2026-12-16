"""第二十九章 第 6 項の **前提** を測る: 今のモデルは花色置換の対称性を既に学べているか。

【なぜこれを先に測るか 2026-08-31】
第 6 項 (花色の置換等変を構造に組み込む) は工期 1 週間で、収益は
「増広が要らなくなるので学習コスト -30%」。だがその論証は
**「対称性を学ぶのに容量と標本を使っている」** という前提に立っている。
一方で第二十九章は同じ節で **「容量は瓶頸ではない (欠適合の側)」** とも書いている。
この 2 つは噛み合っていない。

そして決定的なのは、**今の学習は既に増広で対称性を教えている** ことである。
もし既に十分に学べているなら、構造に埋め込んでも買えるものは小さい。

測り方: 局面 x と、その花色を置換した σ(x) を両方通し、
出力を σ で戻して元と比べる。完全に等変なら一致する。
  方策    : top-1 の一致率、合法手上の KL
  danger  : 相関と平均絶対差
一致率が 99% 台なら「もう学べている」ので第 6 項の値打ちは小さい。
80% 台なら学べておらず、構造で入れる余地がある。

**この探針自身が壊れていないことの確認**として、恒等置換 (perm=[0,1,2]) も
一緒に流す。そこで一致率が 100% にならなければ、置換や逆写像の実装が間違っている。
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F

from feature_extractor import SEQ_PAD_TOKEN
from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset, suit_permutation_tables

RED_CHANNEL_BASE = 4          # チャネル 4/5/6 = 赤5m/赤5p/赤5s


def permute_batch(state, legal, seq, perm):
    """SuitPermutationAugmenter と同じ変換を、バッチに対して行う。

    augmenter の実装をそのまま写すのではなく、同じ規則を独立に書く。
    片方が間違っていれば恒等置換以外で食い違うので、突き合わせにもなる。
    """
    forward, inverse = suit_permutation_tables(perm)
    fwd = torch.from_numpy(forward)
    inv = torch.from_numpy(inverse)

    st = state.clone()
    st[:, :, :3, :] = state[:, :, torch.from_numpy(perm.copy()), :]
    red = st[:, RED_CHANNEL_BASE:RED_CHANNEL_BASE + 3].clone()
    for old_suit in range(3):
        new_suit = int(inverse[old_suit * 9]) // 9
        st[:, RED_CHANNEL_BASE + new_suit] = red[:, old_suit]

    lg = legal.clone()
    lg[:, :34] = legal[:, fwd]
    red_src = torch.tensor([34 + int(forward[s * 9]) // 9 for s in range(3)])
    lg[:, 34:37] = legal[:, red_src]

    pad = seq == SEQ_PAD_TOKEN
    tile = torch.div(seq, 8, rounding_mode="floor").clamp(0, 33)
    rest = seq - tile * 8
    sq = torch.where(pad, seq, inv[tile] * 8 + rest)
    return st, lg, sq, fwd, inverse


def unpermute_policy(p, forward, inverse):
    """置換した入力での方策を、元の牌の並びに戻す。"""
    out = p.clone()
    out[:, :34] = p[:, torch.from_numpy(inverse)]     # 新しい牌 j -> 元の牌
    red_dst = torch.tensor([34 + int(inverse[s * 9]) // 9 for s in range(3)])
    out[:, 34:37] = p[:, red_dst]
    return out


def unpermute_tiles(x, inverse):
    """(B, 3*34) を元の牌の並びに戻す。"""
    b = x.size(0)
    return x.reshape(b, 3, 34)[:, :, torch.from_numpy(inverse)].reshape(b, -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    cli = ap.parse_args()

    payload = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    model.load_state_dict(state)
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
    print(f"デバイス {device} / {n:,} 件")

    perms = [np.array(p) for p in itertools.permutations(range(3))]
    rows = []
    for perm in perms:
        agree = kl_sum = dcorr_n = 0.0
        dmae = 0.0
        seen = 0
        dv_a, dv_b = [], []
        for s in range(0, n, cli.batch):
            b = [ds[int(i)] for i in idxs[s:s + cli.batch]]
            st = torch.stack([x["state_2d"] for x in b])
            cv = torch.stack([x["cond_vec"] for x in b])
            sq = torch.stack([x["seq_hist"] for x in b])
            lg = torch.stack([x["legal_mask"] for x in b])
            with torch.no_grad():
                p0, _, _, d0, _ = model(st.to(device), cv.to(device), sq.to(device))
                p0, d0 = p0.cpu(), d0.cpu()
                st2, lg2, sq2, fwd, inv = permute_batch(st, lg, sq, perm)
                p1, _, _, d1, _ = model(st2.to(device), cv.to(device), sq2.to(device))
                p1, d1 = unpermute_policy(p1.cpu(), fwd.numpy(), inv), unpermute_tiles(d1.cpu(), inv)

            m0 = p0 + (1 - lg) * -1e9
            m1 = p1 + (1 - lg) * -1e9
            agree += float((m0.argmax(-1) == m1.argmax(-1)).sum())
            q0, q1 = F.log_softmax(m0, -1), F.log_softmax(m1, -1)
            kl = (q0.exp() * (q0 - q1)).sum(-1)
            kl_sum += float(kl.clamp(min=0).sum())
            dmae += float((torch.sigmoid(d0) - torch.sigmoid(d1)).abs().sum())
            dv_a.append(torch.sigmoid(d0).reshape(-1).numpy())
            dv_b.append(torch.sigmoid(d1).reshape(-1).numpy())
            seen += len(b)
            dcorr_n += d0.numel()
        r = float(np.corrcoef(np.concatenate(dv_a), np.concatenate(dv_b))[0, 1])
        rows.append((perm.tolist(), agree / seen, kl_sum / seen, dmae / dcorr_n, r))

    print()
    print("=" * 78)
    print("【花色を置換して戻したとき、出力はどれだけ一致するか】")
    print("=" * 78)
    print(f"  {'置換':12s} {'top-1 一致':>10s} {'KL':>10s} {'danger MAE':>11s} {'danger 相関':>11s}")
    for perm, ag, kl, mae, r in rows:
        tag = "恒等 (自己検査)" if perm == [0, 1, 2] else str(perm)
        print(f"  {tag:12s} {ag:10.4f} {kl:10.4f} {mae:11.5f} {r:11.4f}")

    ident = [r for r in rows if r[0] == [0, 1, 2]][0]
    others = [r for r in rows if r[0] != [0, 1, 2]]
    print()
    if ident[1] < 0.9999:
        print("  ★ 恒等置換で一致しない。**この探針の実装が壊れている**。")
        print("     以下の数字は読まないこと。")
        return
    print("  恒等置換は 1.0000 なので、置換と逆写像の実装は正しい。")
    mean_ag = float(np.mean([r[1] for r in others]))
    mean_kl = float(np.mean([r[2] for r in others]))
    print()
    print(f"  非恒等 5 通りの平均: top-1 一致 {mean_ag:.4f} / KL {mean_kl:.4f}")
    print()
    print("  読み方 (第 6 項を投じるかの判断):")
    if mean_ag > 0.99:
        print(f"    一致 {mean_ag:.1%} — **対称性はもう学べている**。")
        print("    構造に埋め込んでも買えるものは小さい。第 6 項の値打ちは低い。")
    elif mean_ag > 0.95:
        print(f"    一致 {mean_ag:.1%} — おおむね学べているが完全ではない。")
        print("    構造で入れる余地は残るが、-30% という見積もりは疑わしい。")
    else:
        print(f"    一致 {mean_ag:.1%} — **学べていない**。")
        print("    増広だけでは足りておらず、構造で入れる価値がある。")
    print()
    print("  注意: これは「学習された対称性の精度」であって、")
    print("  「等変にしたら何ステップ短縮できるか」を直接測ったものではない。")
    print("  一致が高いことは第 6 項の**否定の根拠**にはなるが、")
    print("  一致が低くても -30% が出るとは限らない。")


if __name__ == "__main__":
    main()
