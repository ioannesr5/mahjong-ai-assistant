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

ok = True


def check(name, cond, extra=""):
    global ok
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
# h5 の実測値 (float32 なので厳密には 1.2000000476837158 などになる)
raw = torch.tensor([1.2000000476837158, 0.30000001192092896,
                    -0.10000000149011612, -1.7999999523162842] * 3)
rank = (raw.reshape(-1, 1) - place.reshape(1, -1)).abs().argmin(dim=-1)
check("float32 の丸めがあっても順位が厳密に復元できる",
      torch.equal(rank, torch.tensor([0, 1, 2, 3] * 3)), f"(={rank.tolist()[:4]})")

print("=== 3. expected_placement の正しさ ===")
# 1 位に確信 -> 1.2、均等 -> 4 値の平均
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
# 実データの構成に合わせる: 打牌 75.7% / 応答 21.2% / 立直 3.06%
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

# 勾配そのものが変わることまで見る。損失値だけだと「たまたま近い」を見逃す。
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

print()
print("=== 結果:", "全部通った" if ok else "★ 落ちた項目がある", "===")
sys.exit(0 if ok else 1)
