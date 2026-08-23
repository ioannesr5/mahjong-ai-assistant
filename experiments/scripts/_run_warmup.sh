#!/bin/sh
# --- 価値ウォームアップ: 対戦相手プール走行に対する単一変数対照 ---
# 変えるのは --value-warmup 0 -> 20 の 1 点のみ。
# --opponent sl / kl_beta=1.0 / lr=1.5e-4 / eval 設定は据え置き。
#
# 比較対象:
#   自己対局 150 iter        : 3600 半荘 2.5382 (z=+2.05)  強さは一切変化せず
#   対戦相手プール 100 iter  : 2400 半荘 2.6145 (z=+5.02)  信号は正しくなったが更に悪化
#
# 狙い: explained_var が 0.050 まで落ちている状態で方策を動かすと
# advantage は回報そのもの (大半が牌運) の雑音になる。
# まず 20 iter は V だけ追いつかせ、それから方策を解放する。
# 最初の 20 iter は方策が凍結されているので評価は 25 iter 目から意味を持つ。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 120 \
  --kl-beta 1.0 --opponent sl --value-warmup 20 \
  --eval-interval 25 --eval-hanchan 600 \
  > _ppo_warmup.log 2>&1
echo "warmup rc=$?"
tr '\r' '\n' < _ppo_warmup.log | grep -E "Eval Result|True Best|Warmup"
