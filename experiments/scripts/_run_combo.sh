#!/bin/sh
# --- 合併実験: ppo_epochs=1 + 4倍バッチ ---
# 単独では両方とも有意に届かなかったが、方向は一致し機構は補完的:
#   4倍バッチ    : advantage そのものの雑音を下げる   (-0.0943, z=-2.92)
#   ppo_epochs=1 : 残った雑音を繰り返し過学習しない   (-0.0597, z=-1.85)
#                  explained_var 0.056 -> 0.098 (後30反復平均、75%増)
# 効果が加算的なら平均は 2.47 付近に落ちるはず —— 初めて 2.50 を割る見込み。
#
# 対照:
#   _ppo_opplong      (epochs=4, 1x, opponent sl, kl 1.0, 100 iter): 2.6145
#   _ppo_epochs1      (epochs=1, 1x)                              : 2.5548
#   _ppo_opp_bigbatch (epochs=4, 4x)                              : 2.5202
# 変えるのは epochs と batch の 2 点なので厳密な単一変数ではない。
# ただし両方とも既に単独で測ってあるので、加算性の検証として読める。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 1024 --max-iterations 100 \
  --kl-beta 1.0 --opponent sl --ppo-epochs 1 \
  --eval-interval 25 --eval-hanchan 600 \
  > _ppo_combo.log 2>&1
echo "combo rc=$?"
tr '\r' '\n' < _ppo_combo.log | grep -E "Eval Result|True Best"
