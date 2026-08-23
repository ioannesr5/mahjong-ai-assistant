#!/bin/sh
# 価値ウォームアップ走行の終了を待つ (最大 6 時間)。
n=0
while ! grep -q "warmup rc=" "$TASKOUT" 2>/dev/null; do
  sleep 120
  n=$((n+1)); [ "$n" -gt 180 ] && { echo "TIMEOUT waiting for warmup run"; exit 1; }
done
echo "WARMUP_RUN_DONE"
sleep 30

# --- 対戦相手プール + 4倍バッチ ---
# バッチ実験は自己対局下で回したので信号そのものが誤っていた:
# 平均するほど「自分の弱点を突く」誤った方向に忠実になり、kl 終値 0.885 で最悪の 3.195。
# 対戦相手プールで信号は正しくなった (grp 均値 -0.135、-4.5 SE で「SL に負けている」と正報告)。
# 正しい信号のもとでは平均を増やすほど牌運の雑音が消え、真の改善方向が出るはず ——
# 同じつまみが信号の正誤で逆の予測を与える。ここが検証点。
# 診断済みの病巣 (回報の分散) を直接狙う。新しい仮説を増やすわけではない。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 1024 --max-iterations 100 \
  --kl-beta 1.0 --opponent sl \
  --eval-interval 25 --eval-hanchan 600 \
  > _ppo_opp_bigbatch.log 2>&1
echo "opp_bigbatch rc=$?"
tr '\r' '\n' < _ppo_opp_bigbatch.log | grep -E "Eval Result|True Best"
