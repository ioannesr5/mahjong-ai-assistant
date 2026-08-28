#!/bin/bash
# 第八段: danger 信号の上界を測る。優先度 1 位。
#
# 【問い】残りの伸び代のうち、どれだけが「隠れ状態の推定精度」にあるか。
# 予測 danger の代わりに、他家の手牌から計算した真の危険度で logit を引く。
# 打ち手としては反則だが、この 1 信号の上界としては正しい。
#
# 【λ の量綱】予測は中央値 0.0012 だが真値は 1 家 0.6〜1.0 (3 家で最大 3.0)。
# 同じ λ で約 1000 倍強い。logit 差の分位を覆す範囲から真値側は 0.2〜3。
# 予測側の λ=20 をそのまま当てると方策を壊し、偽の陰性になる。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16

echo "=== 第七段の終了を待つ $(date +%H:%M:%S) ==="
while [ ! -f turn_hard35.csv ]; do sleep 180; done
sleep 20
echo "=== 第七段 終了を確認 $(date +%H:%M:%S) ==="

echo "=== オラクル danger を適用 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe apply_oracle_danger_patch.py || { echo "適用に失敗。中止。"; exit 1; }
if ! .venv/Scripts/python.exe -m py_compile rl_ppo_trainer.py; then
  echo "compile 失敗。git から戻して中止。"; git checkout -- rl_ppo_trainer.py; exit 1
fi
echo "適用と compile を確認"

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "orc_${name}.csv" "$@" > "s8_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s8_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

run "base"
run "pred20" --danger-lambda 20          # 確立済みの設定。同じ牌山での基準線
run "orc05"  --oracle-danger-lambda 0.5
run "orc1"   --oracle-danger-lambda 1
run "orc2"   --oracle-danger-lambda 2
run "orc4"   --oracle-danger-lambda 4
echo "=== 第八段 終了 $(date +%H:%M:%S) ==="

echo; echo "### 基線比 ###"
.venv/Scripts/python.exe -u paired_test.py --prefix orc_
