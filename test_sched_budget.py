"""--max-steps を渡したとき、学習率スケジュールがその予算に収まることを確かめる。

【なぜ要るか】2026-08-31、第十六段の試走 (15,625 ステップ) は
warmup が 18,000 ステップだったため **全区間が warmup 内** で終わっていた。
学習率は --lr に一度も到達せず、cosine 減衰もかからない。
grep では見つからない種類の壊れ方なので、実際に LR を回して確かめる。
"""

from __future__ import annotations

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

LR = 1e-4


def build(sched_steps: int, val_interval: int):
    """supervised_trainer.py の該当箇所と同じ式で組む。"""
    cycles = max(2, sched_steps // max(1, val_interval))
    warmup_cycles = max(1, cycles // 20)
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=LR)
    sch = SequentialLR(
        opt,
        schedulers=[
            LinearLR(opt, start_factor=0.01, total_iters=warmup_cycles),
            CosineAnnealingLR(opt, T_max=max(1, cycles - warmup_cycles), eta_min=1e-6),
        ],
        milestones=[warmup_cycles],
    )
    lrs = [sch.get_last_lr()[0]]
    for _ in range(cycles):
        sch.step()
        lrs.append(sch.get_last_lr()[0])
    return cycles, warmup_cycles, lrs


EPOCH_STEPS = 413_055          # data_v4 の 1 エポック (105,742,269 / 256)
BUDGET = 15_625                # 400 万サンプル / 256
VAL_INTERVAL = 1_500

print("=== 直す前 (エポック全体で決めていた) ===")
cyc, wu, lrs = build(EPOCH_STEPS, VAL_INTERVAL)
wu_steps = wu * VAL_INTERVAL
print(f"  cycles={cyc}  warmup={wu} サイクル = {wu_steps:,} ステップ")
print(f"  予算 {BUDGET:,} ステップは warmup 内か: {BUDGET < wu_steps}")
print(f"  予算到達時の LR ≒ {LR * (0.01 + 0.99 * BUDGET / wu_steps):.2e}  (目標 {LR:.2e})")
assert BUDGET < wu_steps, "直す前が壊れていない -> このテストは何も検出できない"

print("\n=== 直した後 (max_steps を見る) ===")
cyc2, wu2, lrs2 = build(BUDGET, VAL_INTERVAL)
wu_steps2 = wu2 * VAL_INTERVAL
print(f"  cycles={cyc2}  warmup={wu2} サイクル = {wu_steps2:,} ステップ")
print(f"  最大 LR = {max(lrs2):.3e} / 最後の LR = {lrs2[-1]:.3e}")
assert wu_steps2 < BUDGET, f"warmup {wu_steps2} がまだ予算 {BUDGET} を超えている"
assert max(lrs2) >= LR * 0.99, f"LR が --lr に届いていない: {max(lrs2):.3e}"
assert lrs2[-1] < LR * 0.2, f"cosine 減衰が効いていない: 最後 {lrs2[-1]:.3e}"

print("\n  LR の推移:", " ".join(f"{v:.2e}" for v in lrs2))
print("\n合格: --max-steps の予算内で warmup も cosine も完結する")
