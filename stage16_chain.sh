#!/bin/bash
# 第十五段 (data_v4 の構築) の完了を待って、第十六段 (構成の試走) を始める。
#
# 【なぜ別ファイルにするか】stage15_rebuild.sh は今まさに走っている。
# bash はスクリプトをバイト位置で読み進めるので、走行中のファイルを書き換えると
# 途中から違う行を実行する (CLAUDE.md 第六条)。だから追記ではなく別ファイルにする。
#
# 【完了の判定】data_v4/*.h5 の存在では駄目。DatasetWriter は mode="w" で開くので
# **構築を始めた瞬間にファイルは存在する** (CLAUDE.md 第五条)。
# dataset_ready.py は close() が書く report / build_time 属性を見て判定する。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

echo "=== data_v4 の完成を待つ $(date +%H:%M:%S) ==="
for i in $(seq 1 900); do
  if $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
    echo "=== data_v4 完成を確認 $(date +%H:%M:%S) ==="
    $PY dataset_ready.py data_v4
    break
  fi
  # 第十五段そのものが消えていたら、待ち続けても無駄
  $PY proc_alive.py stage15_rebuild.sh
  rc=$?
  if [ $rc -eq 1 ]; then
    echo "★ 第十五段の連鎖が消えた $(date +%H:%M:%S)。第十六段は開始しない。"
    exit 1
  fi
  if [ $rc -ne 0 ]; then
    echo "★ 生存確認そのものが失敗した (終了コード $rc)。待機を続ける"
  fi
  sleep 120
done

if ! $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
  echo "★ data_v4 が完成しなかった。中止する。"; exit 1
fi

sleep 30
bash stage16_pilot.sh
