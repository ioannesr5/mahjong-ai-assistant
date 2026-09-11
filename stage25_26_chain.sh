#!/usr/bin/env bash
# 第二十五段 (立直 bias を v4 で測り直す) と 第二十六段 (v4 の oracle 天井) の連鎖。
#
# 順序と理由:
#   0. 閂: 旗の物差し (verify_batched_knobs) と基線の再現 (verify_baselines_repro)
#   1. 第二十六段 段階 A   短く、使用者の大きな選択 (第 3 項 対 第 4 項) に直結する
#   2. 第二十五段 篩い -> 確認 -> 複製 -> 判定
#   3. 第二十六段 段階 B   段階 A で「遠く未飽和」と言えなかったときだけ
#
# 各腕は arm_runner.py が走らせる (時間方向の分割・再試行・種の集合の検査・
# 構成の控え)。判定台本の終了コードは 0 / 3 / それ以外 の三状態で、
# 「それ以外」は検査そのものの失敗として連鎖を止める。
#
# 予め登録: s25_预登记.md / s26_预登记.md

set -u
export PYTHONIOENCODING=utf-8
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

echo "[chain] 開始 $(date '+%F %T')"

# ---- 0. 閂 -------------------------------------------------------------
for m in batched_eval_verified.txt idx_offset_verified.txt batched_knobs_verified.txt; do
  if [ ! -f "$m" ]; then echo "[chain] ★ 物差しの印 $m が無い。中止"; exit 1; fi
done
if [ ! -f baselines_repro_verified.txt ]; then
  echo "[chain] 基線の再現を確かめる $(date '+%T')"
  $PY verify_baselines_repro.py || { echo "[chain] ★ 基線が再現しない。中止"; exit 1; }
fi
echo "[chain] 閂 通過"

arm () {   # 引数はそのまま arm_runner.py へ
  $PY -u arm_runner.py "$@" || { echo "[chain] ★ 腕 $2 が失敗。中止"; exit 1; }
}

# ---- 1. 第二十六段 段階 A ----------------------------------------------
echo ""
echo "[chain] ===== 第二十六段 段階 A $(date '+%T') ====="
for L in 2 4 8; do
  arm --stem "s26A_o${L}" --base 1000000000 --idx-count 47 --chunk 47 \
      --oracle-danger-lambda "$L"
done
$PY s26_analyze.py A | tee s26_report.txt
RC_A=${PIPESTATUS[0]}
if [ "$RC_A" -ne 0 ] && [ "$RC_A" -ne 3 ]; then
  echo "[chain] ★ s26 段階 A の判定台本が失敗 (rc=$RC_A)。中止"; exit 1
fi

# ---- 2. 第二十五段 ------------------------------------------------------
echo ""
echo "[chain] ===== 第二十五段 篩い $(date '+%T') ====="
for T in m1 0 p1 p2 p3; do
  case "$T" in
    m1) R=-1 ;; 0) R=0 ;; p1) R=1 ;; p2) R=2 ;; p3) R=3 ;;
  esac
  arm --stem "s25s_r${T}" --base 1870000000 --idx-count 79 --chunk 79 \
      --danger-lambda 10 "--riichi-bias=${R}"
done
$PY s25_analyze.py screen | tee s25_report.txt
RC_S=${PIPESTATUS[0]}
if [ "$RC_S" -eq 0 ]; then
  RSTAR=$(cat s25_rstar.txt)
  echo ""
  echo "[chain] ===== 第二十五段 確認 (種基 5e8) 立直 ${RSTAR} $(date '+%T') ====="
  arm --stem s25c --base 500000000 --idx-count 423 --chunk 47 \
      --danger-lambda 10 "--riichi-bias=${RSTAR}"
  echo "[chain] ===== 第二十五段 複製 (種基 1.0/1.3/1.6e9) $(date '+%T') ====="
  K=0
  for B in 1000000000 1300000000 1600000000; do
    K=$(( K + 1 ))
    arm --stem "s25r${K}" --base "$B" --idx-count 141 --chunk 47 \
        --danger-lambda 10 "--riichi-bias=${RSTAR}"
  done
  echo "" >> s25_report.txt
  $PY s25_analyze.py final | tee -a s25_report.txt
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[chain] ★ s25 判定台本が失敗。中止"; exit 1; }
  echo "s25 done $(date '+%F %T')" > s25_done.txt
elif [ "$RC_S" -eq 3 ]; then
  echo "[chain] 第二十五段: 篩いで四档とも 0 より良くない。予め登録どおり確認に進まない"
  echo "s25 done (screen: no candidate) $(date '+%F %T')" > s25_done.txt
else
  echo "[chain] ★ s25 篩いの判定台本が失敗 (rc=$RC_S)。中止"; exit 1
fi

# ---- 3. 第二十六段 段階 B (必要なときだけ) ------------------------------
if [ "$RC_A" -eq 3 ]; then
  LBEST=$(cat s26_best.txt)
  echo ""
  echo "[chain] ===== 第二十六段 段階 B oracle λ=${LBEST} $(date '+%T') ====="
  arm --stem s26B_r1 --base 1000000000 --idx-start 47 --idx-count 94 --chunk 47 \
      --oracle-danger-lambda "$LBEST"
  arm --stem s26B_r2 --base 1300000000 --idx-count 141 --chunk 47 \
      --oracle-danger-lambda "$LBEST"
  arm --stem s26B_r3 --base 1600000000 --idx-count 141 --chunk 47 \
      --oracle-danger-lambda "$LBEST"
  echo "" >> s26_report.txt
  $PY s26_analyze.py B | tee -a s26_report.txt
  [ ${PIPESTATUS[0]} -eq 0 ] || { echo "[chain] ★ s26 段階 B の判定台本が失敗。中止"; exit 1; }
fi
echo "s26 done $(date '+%F %T')" > s26_done.txt

echo ""
echo "[chain] 完了 $(date '+%F %T')"
echo "chain s25+s26 done $(date '+%F %T')" > chain_s25_26_done.txt
