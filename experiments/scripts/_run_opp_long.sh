#!/bin/sh
# --- 対戦相手プール本番: 直前の長走行に対する厳密な単一変数対照 ---
# 変えるのは --opponent self -> sl の 1 点だけ。
# kl_beta=1.0 / lr=1.5e-4 / eval 設定はすべて据え置き。
# 比較対象 (自己対局・同設定・150 iter): 3600 半荘で平均 2.5382 (p=0.041 で SL よりわずかに劣る)。
# 6 回の評価の標準偏差 0.0445 は単発評価の SE 0.0456 とほぼ同じ = 強さは一切変化しなかった。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 100 \
  --kl-beta 1.0 --opponent sl --eval-interval 25 --eval-hanchan 600 \
  > _ppo_opplong.log 2>&1
echo "opplong rc=$?"
tr '\r' '\n' < _ppo_opplong.log | grep -E "Eval Result|True Best"
