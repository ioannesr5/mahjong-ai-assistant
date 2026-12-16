"""第二十九章 第 1 / 第 5 項の実装を検算する。合成データだけ、本物の h5 には触らない。

【何を確かめるか】
 1. 既定 (value_classes=1, dropout=0.30) で **1 ビットも変わっていない**こと。
    既存のチェックポイントがそのまま読めること。これが崩れると
    sl_baseline_frozen.pth を基準にした過去の測定が全部つながらなくなる。
 2. value_classes=4 で順位が target_score_final から厳密に復元できること。
    ウマは (1.2, 0.3, -0.1, -1.8) の 4 値なので argmin |x - uma| で一意に決まる。
 3. expected_placement が順位分布を期待順位点に正しく戻すこと。
 4. 決定種別の重みが **本当に勾配を変える** こと。
    重みを渡しても損失が変わらない、という状態を弾く
    (--epochs-big が黙って効いていなかった 2026-08-30 の再来を防ぐ)。
"""

from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as F

from models import PLACEMENT_POINTS, SmartMahjongMultiTaskNet
from supervised_trainer import masked_cross_entropy

def test_retrain_changes():
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(f"  [{'OK' if cond else '★NG'}] {name} {extra}")
        if not cond:
            ok = False

    print("=== 1. 既定は従来どおりか / 既存チェックポイントが読めるか ===")
    m1 = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
    check("既定の value_classes は 1", m1.value_classes == 1)
    check("value_head の形は (1, 1024)", tuple(m1.value_head.weight.shape) == (1, 1024),
          f"(={tuple(m1.value_head.weight.shape)})")
    try:
        p = torch.load("sl_baseline_frozen.pth", map_location="cpu", weights_only=False)
        sd = p.get("model_state_dict", p.get("model", p))
        m1.load_state_dict(sd)
        check("sl_baseline_frozen.pth を strict で読める", True)
    except Exception as exc:
        check("sl_baseline_frozen.pth を strict で読める", False, f"({type(exc).__name__}: {exc})")

    torch.manual_seed(0)
    st = torch.randn(3, 256, 4, 9); cv = torch.randn(3, 16); sq = torch.randint(0, 273, (3, 72))
    m1.eval()
    with torch.no_grad():
        out1 = m1(st, cv, sq)
    check("出力は 5 つ組", len(out1) == 5)
    check("v_head の形は (3, 1) のまま", tuple(out1[1].shape) == (3, 1), f"(={tuple(out1[1].shape)})")
    with torch.no_grad():
        check("value_classes=1 では expected_placement は素通し",
              torch.equal(m1.expected_placement(out1[1]), out1[1]))

    print("=== 2. 4 way の順位復元 ===")
    m4 = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, value_classes=4)
    check("value_head の形は (4, 1024)", tuple(m4.value_head.weight.shape) == (4, 1024))
    m4.eval()
    with torch.no_grad():
        out4 = m4(st, cv, sq)
    check("v_head の形は (3, 4)", tuple(out4[1].shape) == (3, 4), f"(={tuple(out4[1].shape)})")

    place = torch.tensor(PLACEMENT_POINTS, dtype=torch.float32)
    raw = torch.tensor([1.2000000476837158, 0.30000001192092896,
                        -0.10000000149011612, -1.7999999523162842] * 3)
    rank = (raw.reshape(-1, 1) - place.reshape(1, -1)).abs().argmin(dim=-1)
    check("float32 の丸めがあっても順位が厳密に復元できる",
          torch.equal(rank, torch.tensor([0, 1, 2, 3] * 3)), f"(={rank.tolist()[:4]})")

    print("=== 3. expected_placement の正しさ ===")
    logit_sure = torch.tensor([[50.0, 0.0, 0.0, 0.0]])
    logit_flat = torch.zeros(1, 4)
    ev_sure = float(m4.expected_placement(logit_sure))
    ev_flat = float(m4.expected_placement(logit_flat))
    check("1 位確信なら 1.2", abs(ev_sure - 1.2) < 1e-4, f"(={ev_sure:.4f})")
    check("均等なら 4 値の平均 -0.1", abs(ev_flat - float(np.mean(PLACEMENT_POINTS))) < 1e-5,
          f"(={ev_flat:.4f}, 期待 {np.mean(PLACEMENT_POINTS):.4f})")

    print("=== 4. 決定種別の重みが本当に勾配を変えるか ===")
    torch.manual_seed(1)
    B, C = 256, 54
    logits = torch.randn(B, C, requires_grad=True)
    legal = (torch.rand(B, C) < 0.5).float()
    legal[:, 0] = 1.0
    target = torch.zeros(B, dtype=torch.long)
    dec = torch.tensor([0] * 194 + [1] * 54 + [2] * 8)

    l_none, _ = masked_cross_entropy(logits, legal, target)
    w_flat = torch.ones(3)[dec]
    l_flat, _ = masked_cross_entropy(logits, legal, target, sample_weight=w_flat)
    check("等重みは重み無しと一致する (既定が変わっていない証拠)",
          abs(float(l_none) - float(l_flat)) < 1e-6, f"({float(l_none):.6f} vs {float(l_flat):.6f})")

    w_scaled = (torch.ones(3) * 7.3)[dec]
    l_scaled, _ = masked_cross_entropy(logits, legal, target, sample_weight=w_scaled)
    check("重みの定数倍で損失は変わらない (学習率と交絡しない)",
          abs(float(l_flat) - float(l_scaled)) < 1e-6, f"({float(l_scaled):.6f})")

    w_riichi = torch.tensor([1.0, 1.0, 3.0])[dec]
    l_riichi, _ = masked_cross_entropy(logits, legal, target, sample_weight=w_riichi)
    check("立直を重くすると損失が動く", abs(float(l_flat) - float(l_riichi)) > 1e-4,
          f"({float(l_flat):.6f} -> {float(l_riichi):.6f})")

    g = {}
    for name, w in (("等重み", w_flat), ("立直 3 倍", w_riichi)):
        logits.grad = None
        masked_cross_entropy(logits, legal, target, sample_weight=w)[0].backward()
        g[name] = logits.grad.clone()
    riichi_rows = (dec == 2)
    r_flat = float(g["等重み"][riichi_rows].abs().sum())
    r_w = float(g["立直 3 倍"][riichi_rows].abs().sum())
    check("立直サンプルの勾配が実際に増える", r_w > r_flat * 2.0,
          f"({r_flat:.5f} -> {r_w:.5f}, 比 {r_w/max(r_flat,1e-12):.2f})")

    print("=== 5. 逐牌の空間ヘッド (第 2 項) ===")
    from models import RED5_TILE_IDS  # noqa: E402

    ms = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, spatial_heads=True)
    ms.eval()
    with torch.no_grad():
        ps, vs, ts, ds, ws = ms(st, cv, sq)
    check("方策の形は (3, 54)", tuple(ps.shape) == (3, 54), f"(={tuple(ps.shape)})")
    check("danger の形は (3, 102)", tuple(ds.shape) == (3, 102), f"(={tuple(ds.shape)})")
    check("waits の形は (3, 102)", tuple(ws.shape) == (3, 102), f"(={tuple(ws.shape)})")
    check("tenpai は MLP のまま (3, 3)", tuple(ts.shape) == (3, 3))
    check("policy_out (旧い線形層) はもう存在しない", not hasattr(ms, "policy_out"))

    with torch.no_grad():
        ms.policy_tile[2].weight.zero_(); ms.policy_tile[2].bias.zero_()
        ms.policy_tile[0].weight.zero_(); ms.policy_tile[0].bias.zero_()
        ms.policy_tile[0].weight[0, 0, 0, 0] = 1.0
        ms.policy_tile[2].weight[0, 0, 0, 0] = 1.0
        ms.tile_ctx.weight.zero_(); ms.tile_ctx.bias.zero_()
        for tile in (0, 8, 9, 17, 26, 33):
            probe = torch.zeros(1, 256, 4, 9)
            probe[0, 0, tile // 9, tile % 9] = 5.0
            pt = ms.policy_tile(torch.cat([probe, torch.zeros(1, 64, 4, 9)], dim=1))
            got = int(pt.reshape(1, 2, 36)[0, 0, :34].argmax())
            check(f"マス ({tile//9},{tile%9}) が牌 id {tile} に対応", got == tile, f"(={got})")

    check("赤 5 の牌 id は (4, 13, 22)", RED5_TILE_IDS == (4, 13, 22), f"(={RED5_TILE_IDS})")

    n_old = sum(p.numel() for p in SmartMahjongMultiTaskNet(num_blocks=18).parameters())
    n_new = sum(p.numel() for p in ms.parameters())
    check("パラメータが増えすぎていない (+5% 以内)", abs(n_new - n_old) / n_old < 0.05)

    print("=== 6. 放銃点数の頭と増広 (第 3 項) ===")
    md = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, dealin_head=True)
    md.eval()
    with torch.no_grad():
        o5 = md(st, cv, sq)
        o6 = md(st, cv, sq, want_dealin=True)
    check("既定は 5 つ組のまま", len(o5) == 5)
    check("want_dealin で 6 つ組", len(o6) == 6 and tuple(o6[5].shape) == (3, 102))
    check("dealin_head=False なら属性を持たない",
          not hasattr(SmartMahjongMultiTaskNet(num_blocks=18), "aux_dealin"))

    from supervised_trainer import SuitPermutationAugmenter  # noqa: E402

    rng = np.random.default_rng(3)
    aug = SuitPermutationAugmenter(rng)
    misaligned = 0
    identity = 0
    for trial in range(300):
        w = torch.zeros(3, 34)
        d = torch.zeros(3, 34)
        for seat in range(3):
            for tid in np.random.default_rng(trial * 3 + seat).choice(34, 2, replace=False):
                w[seat, tid] = 1.0
                d[seat, tid] = float(1000 * (tid + 1))
        s2 = torch.zeros(256, 4, 9)
        lm = torch.ones(54)
        sh = torch.full((72,), 272, dtype=torch.int64)
        _, _, _, w2, _, _, d2 = aug(s2, 0, lm, w.reshape(-1).clone(), w.reshape(-1).clone(),
                                    sh, d.reshape(-1).clone())
        w2 = w2.reshape(3, 34); d2 = d2.reshape(3, 34)
        if torch.equal(w2, w):
            identity += 1
        if not torch.equal((d2 > 0).float(), w2):
            misaligned += 1
    check("置換後も点数の台が待ちと一致する", misaligned == 0, f"(ずれ {misaligned}/300)")
    check("恒等でない置換もちゃんと起きている", identity < 200, f"(恒等 {identity}/300)")

    assert ok, "retrain_changes の検算に失敗しました"


if __name__ == "__main__":
    test_retrain_changes()
    sys.exit(0)
