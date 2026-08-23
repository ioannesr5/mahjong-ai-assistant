#!/bin/sh
# シェーピング無しの評価が終わるのを待つ。同時実行は CPU を奪い合って両方汚れる。
while ! grep -q "結果:" _eval_noshaping.log 2>/dev/null; do
  sleep 30
  # 学習も評価も死んでいたら永久に待たない (最大 2 時間)
  n=$((${n:-0}+1)); [ "$n" -gt 240 ] && { echo "TIMEOUT waiting for eval"; exit 1; }
done
echo "NOSHAPING_EVAL_DONE"
sleep 20

# --- 計器読み出し専用の短い走行 (3 iter, 約 5 分) ---
# 目的は explained_var の実測ひとつだけ。仮説 3「SL の value 頭が GRP 回報を
# 説明できていない」を、長い実験を組む前に決着させる。
# シェーピングは既定 (1.0) のまま = これまでの本番設定と同じ起点を測る。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth
MJ_FRESH_START=1 timeout 900 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 3 \
  --eval-interval 1000 \
  > _ppo_evprobe.log 2>&1
echo "evprobe rc=$?"
tr '\r' '\n' < _ppo_evprobe.log | grep -E "^✅ Iter|\[Value\]|\[Loss\]|\[Reward\]"
