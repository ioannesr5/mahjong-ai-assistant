"""--eval-only が v4 (value_classes=4 + 補助頭 2 つ) を載せられるかを確かめる。

【なぜ要るか】rl_ppo_trainer.py の --eval-only は既定の旗でモデルを組んでいた。
第十八段の再学習は構成が違うので、そのままでは strict の load_state_dict が落ちて
対局評価がまったく走らない。12,000 半荘を投じる前にここで潰す。

【どこまで確かめるか】重みが読めるだけでは足りない。評価は
PolicyInferenceWrapper を jit.trace してから回すので、**trace まで通す**。
4-way の価値頭は forward で束縛されるが使われない、という読みが正しいかどうかは
trace が通って policy の形が (N, 54) で出ることで確かめる。

【検出力】直す前が本当に落ちることを先に確認する。それをしないと
「常に通る空の検査」を書いてしまう (CLAUDE.md 第三条)。
"""

from __future__ import annotations

import torch

import actions as A
from models import SmartMahjongMultiTaskNet
from rl_ppo_trainer import PolicyInferenceWrapper, infer_net_config, load_policy_state

V3, V4 = "sl_baseline_frozen.pth", "sl_baseline_frozen_v4.pth"

sa = load_policy_state(V4)[1]
sb = load_policy_state(V3)[1]

# --- 1. 直す前のやり方 (既定の旗) が v4 で本当に落ちること -------------------
old = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18)
try:
    old.load_state_dict(sa)
    raise SystemExit("★ 既定の旗で v4 が読めてしまった。この検査に検出力が無い")
except RuntimeError as exc:
    head = str(exc).split(chr(10))[0]
    print(f"  [OK] 直す前は落ちる: {head[:90]}")

# --- 2. 直した後は両方読めること --------------------------------------------
ca, cb = infer_net_config(sa), infer_net_config(sb)
print(f"  v4 の構成 {ca}")
print(f"  v3 の構成 {cb}")
assert ca["value_classes"] == 4 and ca["dealin_head"] and ca["outcome_head"], \
    f"v4 の構成を読み違えている: {ca}"
assert cb["value_classes"] == 1 and not cb["dealin_head"], \
    f"v3 の構成を読み違えている: {cb}"
assert not ca["spatial_heads"], "空間ヘッドは入れない構成のはず"

a = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **ca)
b = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **cb)
a.load_state_dict(sa)      # strict のまま。落ちたら構成推定が誤り
b.load_state_dict(sb)
a.eval()
b.eval()
print("  [OK] strict のまま v4 / v3 とも読めた")

# --- 3. 前向きが 5 つ組で返り、policy の形が正しいこと ------------------------
s2d = torch.zeros(2, 256, 4, 9)
cvec = torch.zeros(2, 16)
seq = torch.zeros(2, 72, dtype=torch.int64)
with torch.no_grad():
    out = a(s2d, cvec, seq, True)
assert len(out) == 5, f"前向きが 5 つ組でない ({len(out)} 個)。unpack が壊れる"
p, v, tenpai, danger, waits = out
assert p.shape == (2, A.N_ACTIONS), f"policy の形が違う {tuple(p.shape)}"
assert v.shape == (2, 4), f"v4 の価値頭は 4 way のはず {tuple(v.shape)}"
print(f"  [OK] 前向きは 5 つ組 / policy {tuple(p.shape)} / value {tuple(v.shape)}")

# --- 4. 評価と同じ経路 (wrapper + jit.trace) が通ること ----------------------
# ここが本番。4-way の価値頭を束縛したまま trace できるかを見る。
d2d = torch.zeros(1, 256, 4, 9)
dc = torch.zeros(1, 16)
dseq = torch.zeros(1, 72, dtype=torch.int64)
traced = {}
for name, key, m in (("v4 (席 0)", "a", a), ("v3 (席 1-3)", "b", b)):
    w = PolicyInferenceWrapper(m)
    t = torch.jit.trace(w, (d2d, dc, dseq), check_trace=False)
    traced[key] = t
    with torch.no_grad():
        # 評価側は `p_out, _ = traced_rl(...)` と受けて [0] しか使わない
        # (rl_ppo_trainer.py 602-604 行)。だから 4-way の価値頭は評価に影響しない。
        logits, vhead = t(s2d, cvec, seq)
    assert logits.shape == (2, A.N_ACTIONS), f"{name} の trace 出力が違う {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), f"{name} の trace 出力に NaN/Inf がある"
    print(f"  [OK] {name}: jit.trace 通過 / policy {tuple(logits.shape)} 有限 "
          f"/ value {tuple(vhead.shape)} (評価では捨てられる)")

# --- 5. 二つのモデルが実際に違う手を選ぶこと (同じ重みを読んでいないことの確認) ---
with torch.no_grad():
    la = traced["a"](s2d, cvec, seq)[0]
    lb = traced["b"](s2d, cvec, seq)[0]
assert not torch.allclose(la, lb), "v4 と v3 の出力が同一。同じ重みを読んでいる疑い"
print(f"  [OK] v4 と v3 の出力は異なる (最大差 {(la - lb).abs().max():.4f})")

print(chr(10) + "合格: --eval-only は v4 を載せて評価経路まで通せる")
