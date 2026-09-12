#!/usr/bin/env bash
# 第二十七段 —— 対戦相手場の入れ替え。推奨設定は v3 場の外でも成り立つか。
#
# 【なぜ】§56 の制限 1: λ=10 も立直 +2 も、0 席 対 凍結 v3 x3 の場で
# 調整・確認した。-0.0369 はその場に対する数で、別の場に移るとは限らない。
#
# 【設計】相手を素の v4 x3 に替え、0 席に「素の v4」と「整套 (λ=10 + 立直 +2)」。
# 旋钮を分けずに整套で比べる: 分けると各々 z≈3 の縁で両方とも判定が出にくい。
# 牌山は s21 と同じ (1.0/1.3/1.6e9)。どの旋钮の選択にも使っていない。
# v3 場の同じ二腕 (s21_a / s25r) が既にこの牌山にあるので、
# 交互作用を **種ごとに対にして** 見られる。
#
# 予め登録: s27_预登记.md

set -u
export PYTHONIOENCODING=utf-8
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
V4=sl_baseline_frozen_v4.pth

echo "[s27] 開始 $(date '+%F %T')"
for m in batched_eval_verified.txt idx_offset_verified.txt batched_knobs_verified.txt \
         baselines_repro_verified.txt field_v4_verified.txt; do
  if [ ! -f "$m" ]; then echo "[s27] ★ 物差しの印 $m が無い。中止"; exit 1; fi
done
for f in s25r1.list s25r2.list s25r3.list; do
  if [ ! -f "$f" ]; then echo "[s27] ★ v3 場の整套の腕 $f が無い。中止"; exit 1; fi
done
echo "[s27] 閂 通過"

arm () {
  $PY -u arm_runner.py "$@" || { echo "[s27] ★ 腕 $2 が失敗。中止"; exit 1; }
}

K=0
for B in 1000000000 1300000000 1600000000; do
  K=$(( K + 1 ))
  echo ""
  echo "[s27] ===== 第 ${K} 回 (種基 ${B}) $(date '+%T') ====="
  arm --stem "s27_plain_r${K}" --base "$B" --idx-count 141 --chunk 47 --ckpt-b "$V4"
  arm --stem "s27_pkg_r${K}" --base "$B" --idx-count 141 --chunk 47 --ckpt-b "$V4" \
      --danger-lambda 10 "--riichi-bias=2"
done

echo ""
$PY s27_analyze.py | tee s27_report.txt
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "[s27] ★ 判定台本が失敗。中止"; exit 1; }
echo "s27 done $(date '+%F %T')" > s27_done.txt
echo "[s27] 完了 $(date '+%F %T')"
