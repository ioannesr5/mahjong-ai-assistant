#!/bin/bash
# 第十六段 (構成の試走) の完了を待って、第十七段 (反復回数の実験) を始める。
#
# 【なぜ別ファイルか】stage16_pilot2.sh は今まさに走っている。
# bash はバイト位置で読み進めるので、走行中のファイルに追記すると
# 途中から違う行を実行する (CLAUDE.md 第六条)。
#
# 【完了の判定】s16_done_spat.txt が最後の実行の後に書かれる。
# sl_metrics_v3_*.json は検証のたびに書かれるので完了の印にはならない。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

echo "=== 第十六段の完了を待つ $(date +%H:%M:%S) ==="
for i in $(seq 1 300); do
  if [ -f s16_done_spat.txt ]; then
    echo "=== 第十六段の完了を確認 $(date +%H:%M:%S) ==="
    $PY summarize_stage16.py
    break
  fi
  $PY proc_alive.py stage16_pilot2.sh
  rc=$?
  if [ $rc -eq 1 ]; then
    echo "★ 第十六段が消えた $(date +%H:%M:%S)。"
    # 消えていても 3 本とも済んでいるなら進んでよい。
    if [ -f s16_done_spat.txt ]; then
      echo "  だが 3 本とも完了している。第十七段に進む。"
      break
    fi
    echo "  未完のまま消えた。第十七段は開始しない。"
    exit 1
  fi
  if [ $rc -ne 0 ]; then
    # 「検査そのものが失敗した」を「消えた」と読まないこと (CLAUDE.md 第三条)。
    echo "★ 生存確認そのものが失敗した (終了コード $rc)。待機を続ける"
  fi
  sleep 120
done

if [ ! -f s16_done_spat.txt ]; then
  echo "★ 第十六段が完了しなかった。中止する。"; exit 1
fi

sleep 30
bash stage17_repetition.sh
