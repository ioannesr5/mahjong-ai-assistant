#!/bin/sh
# --- 対戦相手プール + 8倍バッチ ---
# 4倍バッチの正しい読み方:
#   4x vs 対戦相手プール単体 (2.6145): -0.0943, z=-2.92  有意
#   4x vs 素の自己対局      (2.5382): -0.018 , z=-0.61  有意でない
# つまり 4倍は「対戦相手プールが与えた損害を戻した」だけで、
# 自己対局を超えても SL を超えてもいない。
#
# ここで見たいのは 1 点だけ:「標本を増やせば牌運の雑音が消える」が本当なら
# 8倍でさらに下がるはず。8倍でも 2.52 前後に釘付けなら、
# 本機の算力スケールでは規模拡大の路線は否定され、目的関数の変更へ綺麗に移れる。
#
# 更新時は全バッチを一度に float32 で device に載せる (rl_ppo_trainer.py:774)。
# 4x=1.05GB は通った。8x=2.11GB は未検証なので、落ちるなら早期に落ちる。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 64800 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 2048 --max-iterations 75 \
  --kl-beta 1.0 --opponent sl \
  --eval-interval 25 --eval-hanchan 600 \
  > _ppo_opp_bb8.log 2>&1
echo "opp_bb8 rc=$?"
tr '\r' '\n' < _ppo_opp_bb8.log | grep -E "Eval Result|True Best"
