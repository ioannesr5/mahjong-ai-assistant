#!/bin/sh
# 候補 1: 評価の口径を確かめる。
# 学習ロールアウトは四席ともサンプリング、評価は貪欲 (argmax)。
# エントロピーは全走行で 0.75 前後 = 方策は決して決定的ではないので、
# 貪欲評価は分布の最頻値しか見ていない。PPO の改善が分布の形に出ていた場合、
# 原理的に見えない。同一チェックポイントを両方の口径で測って確かめる。
CKPT=smart_mahjong_ppo_latest_phase1_iter100.pth
echo "--- 貪欲 (既定) ---"
timeout 2400 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --eval-only $CKPT --eval-only-hanchan 600 > _eval_greedy.log 2>&1
echo "greedy rc=$?"; tr '\r' '\n' < _eval_greedy.log | grep -E "結果:|手番\)"
echo "--- サンプリング ---"
timeout 2400 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --eval-only $CKPT --eval-only-hanchan 600 --eval-sample > _eval_sampled.log 2>&1
echo "sampled rc=$?"; tr '\r' '\n' < _eval_sampled.log | grep -E "結果:|手番\)"
