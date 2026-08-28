#!/bin/bash
# 第五段: 三つ目の牌山で λ=20 をもう 3,200 半荘。第三段と合わせて 6,400 にする。
#
# 【なぜ】第三段は選抜に使っていない種で -0.0328 (SE 0.0173, z=-1.90,
# 両側 p=0.057, 片側 p=0.029) を出した。方向は事前に決めてあったので
# 片側で見れば有意だが、両側では 0.05 をわずかに割れない。
# SD 0.976 から逆算すると、この差を両側 5% で拾うには 3,361 半荘要る。
# 3,200 では **わずかに足りなかった** だけである。
#
# 独立な第三の牌山でもう 3,200 取り、第三段と併合して 6,400 にすれば
# z は約 -2.7 (両側 p ≈ 0.007) になる見込み。どちらに転んでも決着する。
# 併合してよいのは、どちらの牌山も λ=20 の選抜に使っていないからである。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260830
N=3200
W=16

echo "=== 第四段の終了を待つ $(date +%H:%M:%S) ==="
while [ ! -f confirm_ck278dl20.csv ]; do sleep 120; done
sleep 15
echo "=== 第四段 終了を確認 $(date +%H:%M:%S) ==="

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "pool_${name}.csv" "$@" > "s5_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s5_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

run "base"
run "dl20" --danger-lambda 20
echo "=== 第五段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe -u pool_test.py
