#!/bin/bash
# 第九段の再開用。**完了済みの λ を飛ばす**ところだけが stage9_pred_lambda.sh と違う。
#
# 【なぜ別ファイルか 2026-08-29】
# bash はスクリプトをバイト位置で逐次読みする。走っている最中のファイルを
# 書き換えると、次に読む位置がずれて別の行を実行しかねない。
# だから走行中の stage9_pred_lambda.sh には触らず、新しいファイルを置く。
#
# 【1 本の途中では止められない】評価の CSV は 16 worker を集計し終えてから
# 一度に書かれる (rl_ppo_trainer.py:647)。途中で止めるとその 1 本 (約 67 分)
# は丸ごと消える。ただし **評価は読み取り専用** で重みも共有状態も書かない。
# 種を決めれば結果は決定的 (第二十二節で redo_01 と dump_base が完全一致)。
# つまり中断で失うのは時間だけで、データが汚れることは無い。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16
EXPECT=$((N + 1))   # 見出し 1 行 + 半荘 N 行

run () {
  name="$1"; shift
  csv="orc_${name}.csv"
  if [ -f "$csv" ]; then
    lines=$(wc -l < "$csv" | tr -d ' ')
    if [ "$lines" -eq "$EXPECT" ]; then
      echo "=== $name は完了済み ($lines 行)。飛ばす ==="
      return
    fi
    echo "=== $name の CSV は $lines 行で、期待の $EXPECT 行と違う。取り直す ==="
  fi
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "$csv" "$@" > "s9_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s9_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f "$csv" ]; then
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
