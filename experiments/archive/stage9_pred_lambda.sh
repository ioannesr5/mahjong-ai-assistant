#!/bin/bash
# 第九段: danger 頭の予測を **オラクルと同じ λ** で走らせる。
#
# 【第八段の設計の欠陥 2026-08-29】
# 第八段は「オラクル vs 予測」を比べたつもりだったが、掛けた罰の強さが揃って
# いなかった。34 次元に足した後の平均は 予測 0.0180 / 真値 0.0178 とほぼ同じ
# なので λ はそのまま比較できる量なのに、
#     pred は λ=20 (平均の罰 0.36)、オラクルの最良点は λ=4 (0.071)
# と 5 倍ずれていた。λ=20 は 411k のチェックポイントで確認した値を SL に
# そのまま持ち込んだもので、SL 用に取り直していない。
# 雑音の多い信号は最適な λ が小さくなるので、pred20 の空振りは
# 「頭が使えない」ではなく「罰が強すぎた」を測っただけかもしれない。
# 走らせた 2 本からはこの 2 つを分離できない。
#
# 【この段の設計】同じ種 (20261001)、同じ半荘数、同じ worker 数で、
# 予測を λ = 0.5 / 1 / 2 / 4 / 8 で走らせる。orc05/orc1/orc2/orc4 と
# λ ごとに対にできるので、各対の差は **予測の質だけ** になる。
# 基準 orc_base.csv (λ=0, 2.4938) はそのまま使える。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "orc_${name}.csv" "$@" > "s9_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s9_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f "orc_${name}.csv" ]; then
    echo "  ★ $name は CSV を残さなかった。落ちた可能性が高い:"
    tr '\r' '\n' < "s9_${name}.log" | grep -a -E "RuntimeError|Error:" | head -3
  fi
}

run "pred05" --danger-lambda 0.5
run "pred1"  --danger-lambda 1
run "pred2"  --danger-lambda 2
run "pred4"  --danger-lambda 4
run "pred8"  --danger-lambda 8

echo "=== 第九段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe paired_test.py --prefix orc_
