#!/bin/sh
# --- gamma 消融: _ppo_opplong に対する厳密な単一変数対照 ---
# 変えるのは --gamma 1.0 -> 0.99 の 1 点のみ。
# --opponent sl / kl_beta=1.0 / steps-per-worker 256 / eval 設定は据え置き。
# 対照 (同設定・gamma=1.0・100 iter): 2400 半荘 2.6145
#
# 根拠: p0 は 1 半荘で 150+ ステップ。gamma=1.0 だと 1 半荘ぶんの牌運が
# すべて 1 手の advantage に載る。実測 explained_var の上限は約 0.3 で、
# 価値頭だけ訓練すると過学習して逆に下がった (+0.272 -> +0.099)。
# 回報がほぼ予測不能 = advantage の大半が牌運 = 方策勾配が雑音、という診断。
# gamma=0.99 なら 0.99^19 = 0.83 (1 局内はほぼ保つ) / 0.99^150 = 0.22 (半荘跨ぎは減衰)、
# つまり「局を跨いだ牌運の伝播」だけを切る。
#
# 代償を明記する: gamma<1 は GRP 報酬の telescope 性を壊すので、
# 最適化する目的関数はもはや厳密には「最終順位の最大化」ではない。バイアスと分散の交換。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 100 \
  --kl-beta 1.0 --opponent sl --gamma 0.99 \
  --eval-interval 25 --eval-hanchan 600 \
  > _ppo_gamma99.log 2>&1
echo "gamma99 rc=$?"
tr '\r' '\n' < _ppo_gamma99.log | grep -E "Eval Result|True Best|\[GAE\]"
