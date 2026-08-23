#!/bin/sh
# 長走行 (150 iter + 6 回評価) が終わるのを待つ。最大 11 時間。
n=0
while ! grep -q "longrun rc=" "$TASKOUT" 2>/dev/null; do
  sleep 120
  n=$((n+1)); [ "$n" -gt 330 ] && { echo "TIMEOUT waiting for longrun"; exit 1; }
done
echo "LONGRUN_DONE"
sleep 30

# --- 対戦相手プールの煙試験: 3 iter だけ回して配管を確かめる ---
# 見るもの: 落ちないか / samples/s (バッチ分割で落ちないか) /
#           grp 報酬の平均が 0 から離れるか (自己対局では構造的に 0 だった)
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth
MJ_FRESH_START=1 timeout 1800 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 3 \
  --eval-interval 1000 --kl-beta 1.0 --opponent sl \
  > _ppo_oppsmoke.log 2>&1
echo "oppsmoke rc=$?"
tr '\r' '\n' < _ppo_oppsmoke.log | grep -E "^✅ Iter|\[Value\]|\[Reward\]|\[Opponent\]|Traceback|Error"
