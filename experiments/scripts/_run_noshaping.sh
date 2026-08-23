#!/bin/sh
# 低 LR 実験の評価が終わるのを待ってから、次の単変数実験を始める。
# 同時に走らせると GPU/CPU を奪い合って両方の結果が汚れる (過去に OOM で学習を落とした)。
while ! grep -q "結果:" _eval_lowlr.log 2>/dev/null; do
  sleep 30
  # 評価プロセスが死んでいたら永久に待たない
  if ! ls _eval_lowlr.log >/dev/null 2>&1; then sleep 30; fi
done
echo "LOWLR_EVAL_DONE"
sleep 20

# --- 単変数実験: シェーピングを完全に切る。学習率は既定の 1.5e-4 に戻す ---
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth
MJ_FRESH_START=1 timeout 2700 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 20 \
  --eval-interval 1000 --shanten-scale 0 --ukeire-scale 0 \
  > _ppo_noshaping.log 2>&1
echo "train rc=$?"
timeout 1800 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --eval-only smart_mahjong_ppo_latest_phase1_iter20.pth --eval-only-hanchan 600 \
  > _eval_noshaping.log 2>&1
echo "eval rc=$?"
tail -3 _eval_noshaping.log
