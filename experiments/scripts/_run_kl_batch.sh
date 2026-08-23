#!/bin/sh
# 単変数対照 2 本を直列で。同時実行は CPU/GPU を奪い合って両方の結果が汚れる。

# --- 実験 1: KL アンカーを効く強さまで上げる。lr は劣化が最も激しい 1.5e-4 のまま ---
# 実測: kl_beta=0.01 では係数適用後の KL 項が +0.0015、方策項 -0.016 の 1/10。
# アンカーが無いに等しいので、100 倍にして「暴走」仮説を直接試す。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth
MJ_FRESH_START=1 timeout 3600 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 20 \
  --eval-interval 1000 --kl-beta 1.0 \
  > _ppo_klanchor.log 2>&1
echo "kl train rc=$?"
timeout 2400 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --eval-only smart_mahjong_ppo_latest_phase1_iter20.pth --eval-only-hanchan 600 \
  > _eval_klanchor.log 2>&1
echo "kl eval rc=$?"
tail -2 _eval_klanchor.log
sleep 20

# --- 実験 2: バッチを 4 倍に。lr も kl_beta も既定に戻す ---
# 実測: 1 イテレーションぶんの 7,680 ステップは日誌上たった 32-49 局 ≒ 半荘 1 回分。
# 半荘スケールの GRP 回報をこの標本数で推定すればほぼ雑音。勾配雑音仮説の直接検証。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth
MJ_FRESH_START=1 timeout 14400 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 1024 --max-iterations 20 \
  --eval-interval 1000 \
  > _ppo_bigbatch.log 2>&1
echo "batch train rc=$?"
timeout 2400 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --eval-only smart_mahjong_ppo_latest_phase1_iter20.pth --eval-only-hanchan 600 \
  > _eval_bigbatch.log 2>&1
echo "batch eval rc=$?"
tail -2 _eval_bigbatch.log
