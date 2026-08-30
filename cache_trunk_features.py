"""第十三段 その 1: **凍結した trunk の特徴を一度だけ計算して保存する。**

【なぜ要るのか 2026-08-30】
第十二段で precision@1 と順位が対応することが分かった (第四十一章)。
次の問いは「第二十九章の改造で precision を 0.169 から 0.30 まで上げられるのか」で、
これは **対局を回さずに val の h5 だけで測れる**。
ただし頭を何種類も試すたびに 18 ブロックの trunk を通し直すのは無駄なので、
trunk の出力を一度だけ計算して円盤に置く。
以後 head_probe.py はこの円盤の中身だけを読んで、頭を数分で学習できる。

【何を保存するか】
  map    (N, 256, 4, 9) fp16  res_blocks を出た直後の特徴地図。1x1 conv 頭の入力。
  hidden (N, 1024)      fp16  fusion_fc を出た後。**今の aux_danger の入力そのもの**。
                              系列 (捨て牌履歴) の情報は cross_attention 経由で
                              ここにしか入っていないので、両方保存しないと
                              「1x1 conv にしたら系列情報が消えた」という交絡が起きる。
  danger (N, 102)       fp16  target_danger = waits * (立直 1.0 / 非立直 0.6)
  waits  (N, 102)       uint8 target_waits > 0。precision@1 の正解はこれ。

【牌 id と (4,9) の対応】feature_extractor.py の末尾で
    tensor_1d (256, 34) -> pad で (256, 36) -> reshape (256, 4, 9)
なので **牌 id i は (i // 9, i % 9)**、34 番目と 35 番目のマスは常に 0 のパディング。
conv 頭の出力 (B, 3, 4, 9) を flatten して先頭 34 個を取れば (B, 3, 34) になる。

【自己検査】trunk の計算はここで forward を書き写している以上、
models.py が変わると静かにずれる。そこで最初のバッチで
  model.aux_danger(ここで作った hidden)  と  model(...) が返す aux_d
を突き合わせ、合わなければ **その場で中止する**。書き写しのずれを見逃さないため。

【val の取り方】precision_probe.py と同じ np.linspace で取る。
そうすれば「元の頭を cached hidden に通したら precision@1 = 0.1692 が再現する」
という端から端までの検算ができる。既定の 12,000 件もそれに合わせてある。
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from models import SmartMahjongMultiTaskNet
from supervised_trainer import MahjongSupervisedDataset


def pick_device() -> torch.device:
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def trunk_forward(model, state_2d, cond_vec, seq_hist):
    """models.py の forward から **trunk と hidden だけ** を取り出したもの。

    forward をそのまま呼ぶと中間の特徴地図が捨てられてしまうので写している。
    写しである以上ずれる危険があるため、呼び出し側で必ず検算すること。
    """
    out = F.relu(model.bn_init(model.conv_init(state_2d)))
    for block in model.res_blocks:
        out = block(out, cond_vec)
    trunk_map = out                                   # (B, 256, 4, 9)

    cnn_query = model.cnn_proj(out.view(out.size(0), -1))
    seq_kv = model.seq_encoder(seq_hist)
    fused = model.cross_attention(cnn_query, seq_kv)
    hidden = model.fusion_fc(fused)                   # (B, 1024)
    return trunk_map, hidden


def verify_transcription(model, batch, device) -> None:
    """写した trunk_forward が本物の forward と一致するかを確かめる。"""
    st = batch["state_2d"].to(device)
    cv = batch["cond_vec"].to(device)
    sq = batch["seq_hist"].to(device)
    with torch.no_grad():
        _, hidden = trunk_forward(model, st, cv, sq)
        mine = model.aux_danger(hidden).to(torch.float32).cpu().numpy()
        _, _, _, real, _ = model(st, cv, sq, rl_mode=False)
        real = real.to(torch.float32).cpu().numpy()
    gap = float(np.abs(mine - real).max())
    print(f"  [検査] 写した trunk と本物の forward の最大差 {gap:.3e}")
    if gap > 1e-3:
        raise SystemExit(
            "★ trunk_forward が models.py の forward と一致しない。\n"
            "  models.py の構造が変わった可能性がある。写しを直すまで先に進まない。"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--data", required=True, help="data_v3/train_dataset.h5 など")
    ap.add_argument("--out", required=True, help="保存先の接頭辞 (例 cache/tr)")
    ap.add_argument("--n", type=int, default=300_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pick", choices=("linspace", "random"), default="random",
                    help="linspace は precision_probe.py と同じ取り方 (val 用)")
    ap.add_argument("--seed", type=int, default=20260830)
    cli = ap.parse_args()

    os.makedirs(os.path.dirname(cli.out) or ".", exist_ok=True)

    payload = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    model.load_state_dict(state)
    model.eval()                      # Dropout / BatchNorm を必ず推論側にする
    device = pick_device()
    model.to(device)

    ds = MahjongSupervisedDataset(cli.data, is_train=False)   # 増強はしない
    total = len(ds)
    n = min(cli.n, total)
    if cli.pick == "linspace":
        idxs = np.linspace(0, total - 1, n).astype(np.int64)
    else:
        idxs = np.sort(np.random.default_rng(cli.seed).choice(total, n, replace=False))
    print(f"デバイス {device} / 母集団 {total:,} から {n:,} 件 ({cli.pick})")

    loader = DataLoader(
        Subset(ds, idxs.tolist()), batch_size=cli.batch, shuffle=False,
        num_workers=cli.workers, pin_memory=False,
    )

    mm_map = np.lib.format.open_memmap(f"{cli.out}_map.npy", mode="w+",
                                       dtype=np.float16, shape=(n, 256, 4, 9))
    mm_hid = np.lib.format.open_memmap(f"{cli.out}_hidden.npy", mode="w+",
                                       dtype=np.float16, shape=(n, 1024))
    mm_dng = np.lib.format.open_memmap(f"{cli.out}_danger.npy", mode="w+",
                                       dtype=np.float16, shape=(n, 102))
    mm_wts = np.lib.format.open_memmap(f"{cli.out}_waits.npy", mode="w+",
                                       dtype=np.uint8, shape=(n, 102))

    done, t0, checked = 0, time.time(), False
    for batch in loader:
        if not checked:
            verify_transcription(model, batch, device)
            checked = True
        st = batch["state_2d"].to(device)
        cv = batch["cond_vec"].to(device)
        sq = batch["seq_hist"].to(device)
        with torch.no_grad():
            tmap, hidden = trunk_forward(model, st, cv, sq)
        b = st.size(0)
        mm_map[done:done + b] = tmap.to(torch.float32).cpu().numpy().astype(np.float16)
        mm_hid[done:done + b] = hidden.to(torch.float32).cpu().numpy().astype(np.float16)
        mm_dng[done:done + b] = batch["target_danger"].numpy().astype(np.float16)
        mm_wts[done:done + b] = (batch["target_waits"].numpy() > 0).astype(np.uint8)
        done += b
        if done % (cli.batch * 40) < cli.batch:
            el = time.time() - t0
            print(f"  {done:,}/{n:,}  {done/max(el,1e-9):.0f} 件/秒  "
                  f"残り {(n-done)/max(done/max(el,1e-9),1e-9)/60:.1f} 分", flush=True)

    mm_map.flush(); mm_hid.flush(); mm_dng.flush(); mm_wts.flush()
    gb = (n * (256 * 4 * 9 * 2 + 1024 * 2 + 102 * 2 + 102)) / 1024 ** 3
    print(f"完了 {done:,} 件 / {time.time()-t0:.0f} 秒 / 約 {gb:.2f} GB")
    np.save(f"{cli.out}_idx.npy", idxs)     # どのサンプルを使ったか残す


if __name__ == "__main__":
    main()
