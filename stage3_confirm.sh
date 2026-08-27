#!/bin/bash
# 第三段: 別の牌山で確かめ直す。
#
# 【なぜこれが要るか】lambda=20 は 12 個の比較の中から「一番良かったもの」として
# 選ばれた。選抜に使ったのと同じ標本で検定すると、選抜のぶんだけ有意に出やすい
# (12 回試せば 5% 水準の偽陽性が 0.6 個は出る勘定)。選抜に使っていない牌山で
# 測り直して初めて「効いた」と言える。
#
# 種を 20260829 に変え、半荘数を 3200 に増やす (対応差の SE を約 0.02 まで下げる)。
# worker 数は 2 走行で必ず揃える。種が seed_base + worker_id*1e6 + idx で決まるため、
# worker 数が違うと別の牌山になり突き合わせができない。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260829
N=3200
W=16

echo "=== 第二段の終了を待つ $(date +%H:%M:%S) ==="
while [ ! -f best_lambda.txt ]; do sleep 60; done
LAM=$(cat best_lambda.txt)
echo "=== 第二段 終了。確かめる lambda = $LAM  $(date +%H:%M:%S) ==="

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "confirm_${name}.csv" "$@" > "s3_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s3_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

run "base"
run "dl${LAM}" --danger-lambda "$LAM"
echo "=== 第三段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe -u paired_test.py --prefix confirm_
