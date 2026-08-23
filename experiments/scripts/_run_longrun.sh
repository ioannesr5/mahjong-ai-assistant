#!/bin/sh
# バッチ実験の評価が終わるのを待つ (最大 3 時間)。
n=0
while ! grep -q "結果:" _eval_bigbatch.log 2>/dev/null; do
  sleep 30
  n=$((n+1)); [ "$n" -gt 360 ] && { echo "TIMEOUT waiting for bigbatch eval"; exit 1; }
done
echo "BIGBATCH_EVAL_DONE"
tail -2 _eval_bigbatch.log
sleep 20

# --- 本番: 検証済みの安全な設定で長く回す ---
# これまでの 5 本はすべて 20 イテレーション = 15 万ステップしかない。
# 「PPO が SL を超えられるか」はまだ一度も試されていない。
# kl_beta=1.0 は lr=1.5e-4 のまま kl 終値を 0.044 に抑えた実測済みの設定
# (低 lr の 0.095 よりさらに小さく、しかも歩幅は 15 倍)。
# フェーズ昇格と kl 半減はどちらも it>=1000 でしか発火しないので、
# 150 イテレーションのあいだ設定は固定されたままになる。単一相・単一変数。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 150 \
  --kl-beta 1.0 --eval-interval 25 --eval-hanchan 600 \
  > _ppo_longrun.log 2>&1
echo "longrun rc=$?"
tr '\r' '\n' < _ppo_longrun.log | grep -E "Eval Result|True Best"
