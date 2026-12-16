#!/usr/bin/env bash
# 第二十九段 —— data_v5 (2019-2024) を構築する。**使用者が「開始」と言うまで走らせない。**
#
# 使い方:
#   bash stage29_build_v5.sh          計画と前提の確認だけ表示して終わる (何も書かない)
#   bash stage29_build_v5.sh start v2 構築を始める / 一時停止から再開する
#                                    (特徴量の版 v1 / v2 を必ず書く。2026-09-17 から。書き忘れで旧特徴の
#                                     270 GB を黙って作らないため。既定値は置かない)
#
# 一時停止:
#   作業ディレクトリに build_stop.flag を作る (touch build_stop.flag)。または Ctrl+C。
#   今の分片 (約 9 分ぶん) を捨てて止まり、終了コード 3 を返す。
#   **同じ `bash stage29_build_v5.sh start` で続きから再開する。**
#
# 【なぜ data_builder_sharded.py か】§60。要点:
#   ・2024 年の切分を data_v4 と同じに保つ (保たないと data_v4 の val が v5 の train に入る)
#   ・分片ごとに原子的に完成させるので、停止・再起動で失うのは高々 1 分片
#   ・停止の終了コードは 3。0 は全部できて検査も通ったときだけ
#
# 【耗時と容量】data_v4 (184,425 局) の実測 1 時間 26 分から、v5 (1,098,586 局) は約 8.5 時間、約 270 GB。

set -u
export PYTHONIOENCODING=utf-8
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
OUT=data_v5
NEED_GB=210   # schema 7 ビットパックによる v2 構築の目安 (実測 0.182 MB/局 x 110 万局 = 約 200 GB。再開時は 20 GB)

echo "=== 第二十九段 data_v5 の構築 $(date '+%F %T') ==="

# ---- 前提の確認 (書き込みなし) ----------------------------------------------
fail=0
for f in data_builder_sharded.py dataset_ready.py player_skill_index.json data_v4/train_dataset.h5 data_v4/val_dataset.h5 data_v4/test_dataset.h5; do
  if [ ! -e "$f" ]; then echo "★ $f が無い"; fail=1; fi
done
for y in 2019 2020 2021 2022 2023 2024; do
  if [ ! -d "data/logs/${y}_mjai" ]; then echo "★ data/logs/${y}_mjai が無い"; fail=1; fi
done
FREE_GB=$($PY -c "import shutil; print(int(shutil.disk_usage('.').free/1e9))")
if [ -e "$OUT/build_config.json" ]; then
  NEED_CHECK=20
else
  NEED_CHECK="$NEED_GB"
fi
echo "    空き容量 ${FREE_GB} GB (必要の目安 ${NEED_CHECK} GB)"
if [ "$FREE_GB" -lt "$NEED_CHECK" ]; then echo "★ 空き容量が足りない"; fail=1; fi
if [ -e build_stop.flag ]; then echo "★ build_stop.flag が残っている。消してから始めること"; fail=1; fi
if [ -e "$OUT/build_manifest.json" ]; then
  echo "    $OUT は完成済み (build_manifest.json がある)"
fi
[ "$fail" -eq 0 ] || { echo "前提が揃わない。中止"; exit 1; }
echo "    前提 確認"

if [ "${1:-}" != "start" ]; then
  echo ""
  echo "計画だけ表示した。構築は始めていない。"
  echo "始めるには: bash stage29_build_v5.sh start v2   (特徴量の版 v1 / v2 を必ず書く)"
  exit 0
fi
FEATURES="${2:-}"
case "$FEATURES" in
  v1|v2) echo "    特徴量の版: $FEATURES" ;;
  *) echo "★ 特徴量の版 (v1 / v2) が書かれていない: '$FEATURES'。中止"; exit 1 ;;
esac
if [ "$FEATURES" = "v2" ] && [ ! -e "$OUT/build_config.json" ] && [ "$FREE_GB" -lt 210 ]; then
  echo "★ schema 7 v2 の v5 は約 200 GB (最低 210 GB 空きが必要)。空き ${FREE_GB} GB では足りない。中止"; exit 1
fi

# ---- 構築 (一時停止から再開する場合も同じ) ------------------------------------
$PY -u data_builder_sharded.py --logs data/logs --out "$OUT" \
    --preserve-dir data/logs/2024_mjai --preserve-seed 20260818 --preserve-from data_v4 \
    --seed 20260818 --shard-games 20000 --skill-index player_skill_index.json \
    --stop-file build_stop.flag --features "$FEATURES"
rc=$?

if [ "$rc" -eq 3 ]; then
  echo ""
  echo "=== 一時停止 $(date '+%F %T') ==="
  echo "    再開: bash stage29_build_v5.sh start $FEATURES"
  exit 3
fi
if [ "$rc" -ne 0 ]; then
  echo "★ 構築が終了コード $rc で落ちた。完成の印は書かない"
  exit "$rc"
fi

# ---- 完成の検査。通ったら最後に印を書く ---------------------------------------
if ! $PY dataset_ready.py "$OUT"; then
  echo "★ 構築器は 0 を返したが dataset_ready が未完と判じた。印は書かない"
  exit 1
fi
date '+%F %T' > s29_done.txt
echo "=== 第二十九段 完了 $(date '+%F %T') ==="
