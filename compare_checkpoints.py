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


def infer_config(sd: dict) -> dict:
    """重みの形から構成を読み取る。

    【なぜ CLI の旗にしないか】第十六段の 3 本は構成がそれぞれ違う
    (base は価値 1 way・空間ヘッド無し、full は 4 way・空間ヘッド有り・補助頭 2 つ)。
    人が旗を並べると取り違える余地があり、取り違えたまま strict=False で読むと
    **黙って一部の重みが初期値のまま**になって、意味の無い比較結果が出る。
    重みそのものから決めれば取り違えようがない。
    """
    return dict(
        value_classes=int(sd["value_head.weight"].shape[0]),
        spatial_heads=any(k.startswith("tile_ctx.") for k in sd),
        dealin_head=any(k.startswith("aux_dealin.") for k in sd),
        outcome_head=any(k.startswith("aux_outcome.") for k in sd),
    )


def load_model(path: str, device: torch.device) -> tuple[SmartMahjongMultiTaskNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload.get("model_state_dict", payload.get("model", payload))
    from models import build_model_from_config, feature_version_of, infer_arch_config
    arch = infer_arch_config(sd)
    fv = feature_version_of(arch)
    cfg = {**infer_config(sd), "features": fv, "arch_kind": arch.get("arch_kind", "legacy")}
    # 入力の形まで重みから決める。v1 の重みなら従来と同じ構成になる
    model = build_model_from_config(arch)
    # strict=True のまま読む。構成がずれていたら **黙って一部を捨てる**のではなく
    # ここで落ちてほしい (CLAUDE.md 第三条: 検証は間違いが出る所まで届かせる)。
    # 読めたこと自体が、上で読み取った構成が正しいことの証拠になる。
    model.load_state_dict(sd)
    model.eval().to(device)
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--ckpt-b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--data", default="data_v4/val_dataset.h5")
    ap.add_argument("--data-b", default=None,
                    help="B だけ別の h5 で読む (特徴量の版が違う腕の比較、第二十九段)。"
                         "行ごとに対局・局・手番・席・正解手・決定種別が A の h5 と同一であることを確かめる")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6,
                    help="h5 を読む過程の数。行の並びは変えないので結果は同じ (0 で従来の逐次読み)")
    # 構成は重みから読み取るので旗にしない。旗にすると取り違えたときに
    # **黙って初期値のまま**の重みができて、意味の無い比較結果が出る。
    # 【なぜ既定が on か】stage17_repetition.sh が既にこのスクリプトを
    # 引数付きで呼んでおり、走行中なので書き換えられない (CLAUDE.md 第六条)。
    # 既定を on にしておけば第十七段の呼び出しはそのまま動く。
    #
    # 【なぜ切れるようにするか】判定文は **第十七段の問い専用** で、
    # 「池を大きくすると効く / data_v5 を作る」と書く。第十六段の構成比較に
    # 同じ道具を使うと、その結論が無関係な比較結果の末尾に印字される。
    # 実際 2026-08-31 に s16_paired.log でそうなった。
    ap.add_argument("--no-verdict", dest="verdict", action="store_false",
                    help="第十七段用の判定文を出さない (別の問いに流用するとき)")
    ap.add_argument("--effect", type=float, default=0.002,
                    help="事前に決めた効果量のしきい値 (打牌精度)")
    cli = ap.parse_args()

    device = pick_device()
    ma, cfg_a = load_model(cli.ckpt_a, device)
    mb, cfg_b = load_model(cli.ckpt_b, device)

    ds = MahjongSupervisedDataset(cli.data, is_train=False)
    ds_b = MahjongSupervisedDataset(cli.data_b, is_train=False) if cli.data_b else ds
    for label, cfg, d in (("A", cfg_a, ds), ("B", cfg_b, ds_b)):
        want = "v2" if d.v2 else "v1"
        if cfg["features"] != want:
            raise SystemExit(f"★ {label} のモデルは特徴量 {cfg['features']} だが、読む h5 は {want}")
    if len(ds_b) != len(ds):
        raise SystemExit(f"★ A の h5 は {len(ds):,} 行、B は {len(ds_b):,} 行。行が対応しない")
    n = min(cli.n, len(ds))
    # 等間隔に取る。val は対局単位でシャッフル済みなので偏らない。
    idxs = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    if ds_b is not ds:
        import h5py
        keys = ("game_id", "kyoku_id", "step_id", "actor", "target_action", "decision_type")
        # 【2026-09-24】散点の索引 (fa[k][idxs]) は 100 万点で 20 分以上かかる。
        # 列は小さい (int8〜int32 x 590 万行) ので丸ごと読んでから numpy で引く
        with h5py.File(cli.data, "r") as fa, h5py.File(cli.data_b, "r") as fb:
            for k in keys:
                ca, cb_ = fa[k][:], fb[k][:]
                if not np.array_equal(ca[idxs], cb_[idxs]):
                    raise SystemExit(f"★ 列 {k} が A と B の h5 で食い違う。同じ局面を比べていない")
        print(f"  A と B の h5 は比べる {n:,} 行で {', '.join(keys)} が一致")
    print(f"デバイス {device} / {n:,} 件 / A {cli.data}" + (f" / B {cli.data_b}" if cli.data_b else ""))
    print(f"  A = {cli.label_a}  ({cli.ckpt_a})")
    print(f"      構成 {cfg_a}")
    print(f"  B = {cli.label_b}  ({cli.ckpt_b})")
    print(f"      構成 {cfg_b}")

    cnt = np.zeros(3, dtype=np.int64)
    hit_a = np.zeros(3, dtype=np.int64)
    hit_b = np.zeros(3, dtype=np.int64)
    # McNemar の分子: 食い違った対のうち、どちらが正解だったか
    only_b = np.zeros(3, dtype=np.int64)   # B だけ正解
    only_a = np.zeros(3, dtype=np.int64)   # A だけ正解

    # 【2026-09-24】h5 の 1 行読みは約 11 ms で、100 万行だと 3 時間かかる (第三十段で実測)。
    # DataLoader で読みだけ並列にする。**行の並びは idxs のまま** なので結果は逐次読みと同じ
    # (--workers 0 で従来の経路)。第三十段の比較を 3 回するので効く。
    loaders = []
    for d in (ds, ds_b) if ds_b is not ds else (ds,):
        loaders.append(torch.utils.data.DataLoader(
            torch.utils.data.Subset(d, idxs.tolist()), batch_size=cli.batch, shuffle=False,
            num_workers=cli.workers, pin_memory=False))
    it_b = iter(loaders[1]) if len(loaders) > 1 else None
    s = 0
    for ba in loaders[0]:
        bb = next(it_b) if it_b is not None else ba
        st, cv, sq = (ba["state_2d"].to(device), ba["cond_vec"].to(device), ba["seq_hist"].to(device))
        st_b, cv_b, sq_b = (bb["state_2d"].to(device), bb["cond_vec"].to(device), bb["seq_hist"].to(device))
        lg = ba["legal_mask"]
        tgt = ba["target_action"].numpy()
        dec = ba["decision_type"].numpy()
        if it_b is not None and not np.array_equal(tgt, bb["target_action"].numpy()):
            raise SystemExit("★ A と B の batch で正解手が食い違う。並びがずれている")

        with torch.no_grad():
            pa = ma(st, cv, sq)[0].cpu()
            pb = mb(st_b, cv_b, sq_b)[0].cpu()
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
        s += len(tgt)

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
    if not cli.verdict:
        print()
        print("  (--no-verdict: この比較は第十七段の問いではないので判定文は出さない)")
        return
    print()
    print("=" * 78)
    print("【判定 — 第十七段の問い (池の大きさ) について、走らせる前に決めた規則】")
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
