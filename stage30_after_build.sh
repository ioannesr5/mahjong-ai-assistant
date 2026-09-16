#!/usr/bin/env bash
# data_v2p の構築 (experiments/s29/build_v2p.log の末尾に exit=N を書く包み) が終わるのを待ち、
# 0 なら stage30_pilot.sh を起動する。0 以外 (一時停止 3 を含む) なら何もせず止まる。
#
# 【三つの状態を分ける】ログが読めない・まだ終わっていない・終わった、を取り違えない
# (CLAUDE.md 第三条: 「検査が失敗した」を「条件が偽」と読まない)。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
LOG=experiments/s29/build_v2p.log
echo "=== 構築の終わりを待つ $(date '+%F %T') ==="
while true; do
  if [ ! -r "$LOG" ]; then
    echo "★ $LOG が読めない。待機をやめる"; exit 1
  fi
  code=$(grep -a '^exit=' "$LOG" | tail -1 | sed -n 's/^exit=\([0-9]*\).*/\1/p')
  if [ -n "$code" ]; then break; fi
  sleep 60
done
echo "=== 構築が終了コード $code で終わった $(date '+%F %T') ==="
if [ "$code" != "0" ]; then
  echo "★ 0 でないので第三十段は始めない"
  date '+%F %T' > experiments/s29/build_v2p_not_ok.txt
  exit 1
fi
bash stage30_pilot.sh
rc=$?
echo "=== stage30_pilot.sh 終了コード $rc $(date '+%F %T') ==="
exit $rc
