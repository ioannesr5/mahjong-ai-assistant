#!/bin/bash
# 第八段の再開。base と pred20 は完走済み (orc_base.csv / orc_pred20.csv) なので
# オラクルの 4 本だけ走らせる。
#
# 【前回落ちた理由】搶槓の応答窓など、槓宣言者が替わり牌で一時的に 14 枚に
# なっている局面で waits_of_hand が ValueError。worker に例外処理が無かったため
# 16 本中 4 本が黙って死に、親は result_queue.get() で 4 時間止まっていた。
# 修正済み: 席ごとに 13 枚を確認して飛ばす / worker の例外を queue に返す /
# get に 3 時間の timeout。故意に例外を注入して親が即座に落ちることを確認済み。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "orc_${name}.csv" "$@" > "s8_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s8_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f "orc_${name}.csv" ]; then
    echo "  ★ $name は CSV を残さなかった。落ちた可能性が高い:"
    tr '\r' '\n' < "s8_${name}.log" | grep -a -E "RuntimeError|Error:" | head -3
  fi
}

run "orc05" --oracle-danger-lambda 0.5
run "orc1"  --oracle-danger-lambda 1
run "orc2"  --oracle-danger-lambda 2
run "orc4"  --oracle-danger-lambda 4
echo "=== 第八段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe -u paired_test.py --prefix orc_
