#!/bin/sh
# --- 候補 2: ppo_epochs 4 -> 1。_ppo_opplong に対する厳密な単一変数対照 ---
# --opponent sl / kl_beta=1.0 / steps-per-worker 256 / gamma=1.0 / eval 設定は据え置き。
# 対照 (同設定・ppo_epochs=4・100 iter): 2400 半荘 2.6145
#
# 根拠: 同じロールアウトを 4 回使い回しているが、そのデータの advantage は
# 八割が牌運。CRN 探針の実測 (200 牌山 × 5 軌跡):
#   逐局回報の分散のうち、配牌 (牌山間) が説明するのは僅か 20%。
#   残り 80% は対局の過程で生まれる —— つまり advantage はほぼ雑音。
# 雑音が支配するデータで 4 epoch 回すのは雑音を過学習しているのと同じ。
#
# この機構は既に別の場所で観測済み: 価値ウォームアップで価値頭だけを
# 20 反復訓練したとき、explained_var は +0.272 -> +0.099 と下がった
# (all_old_values を使うので、これは標本外汎化の指標)。方策頭が免れる理由はない。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 100 \
  --kl-beta 1.0 --opponent sl --ppo-epochs 1 \
  --eval-interval 25 --eval-hanchan 600 \
  > _ppo_epochs1.log 2>&1
echo "epochs1 rc=$?"
tr '\r' '\n' < _ppo_epochs1.log | grep -E "Eval Result|True Best"
