#!/bin/bash
# 次の判断点まで待つ。終わったら抜けて、Claude 側に通知が入る。
#
# 【抜ける条件は 3 つ。成功だけを見張らないこと】
#   1. 目当ての done マーカが出た            (正常)
#   2. 見張りが再開回数の上限に達した        (自動では直せない)
#   3. 見張り自身が死んでいて、連鎖も死んだ  (誰も面倒を見ていない)
# 2 と 3 を入れないと、連鎖が壊れたときに **静かなまま** になり、
# 「まだ走っている」と見分けがつかない。
#
# 【proc_alive.py の終了コードを 3 状態で扱う】0=生存 / 1=不在 / 2=誤用。
# 2 を「不在」と読むのが過去に事故を起こした形なので、2 のときは待ち続ける。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
MARKER="$1"
LIMIT="${2:-2000}"

for i in $(seq 1 "$LIMIT"); do
  if [ -f "$MARKER" ]; then
    echo "到達: $MARKER が出た $(date +%H:%M:%S)"
    exit 0
  fi
  if [ -f watchdog.log ] && grep -aq "再開回数が上限" watchdog.log; then
    echo "★ 見張りが再開の上限に達した $(date +%H:%M:%S)"
    exit 2
  fi

  $PY proc_alive.py stage_watchdog.py; wd=$?
  $PY proc_alive.py supervised_trainer.py; tr_=$?
  if [ $wd -eq 1 ] && [ $tr_ -eq 1 ]; then
    # 見張りも訓練も居ない。連鎖のシェルだけ生きている場合もあるので確認する。
    $PY proc_alive.py stage16_pilot2.sh; a=$?
    $PY proc_alive.py stage17_repetition.sh; b=$?
    $PY proc_alive.py compare_checkpoints.py; c=$?
    if [ $a -eq 1 ] && [ $b -eq 1 ] && [ $c -eq 1 ]; then
      echo "★ 見張りも連鎖も見つからない $(date +%H:%M:%S)"
      exit 3
    fi
  fi
  sleep 60
done
echo "★ 待ち時間の上限に達した $(date +%H:%M:%S)"
exit 4
