#!/usr/bin/env bash
# 2 つの重みを同じ牌山で戦わせ、対応のある順位差を出す。汎用の実行係。
#
# 【stage19_eval.sh との違い】あちらは rl_ppo_trainer.py の
# multiprocessing 経路 (CPU / 1 手ずつ batch=1 / 12 過程) を呼んでいた。
# こちらは batched_eval.py (局をまたいで batch にまとめる / DirectML) を呼ぶ。
# **同じ種で逐行同じ結果が出ることは verify_batched_eval.py で確かめる。**
# 確かめる前にこれを本番に使ってはいけない。
#
# 【なぜ回に分けるか】一気に回すと途中で止めたとき何も残らない。
# 1 回ぶん (両者) が終わるたびに印を書き、そこまでの合算で検定できるようにする。
#
# 【種が衝突しないこと】種 = base + slot_id*1e6 + idx。
# slot 数を S、1 slot あたり P とすると使う範囲は base + [0, (S-1)*1e6 + P-1]。
# BASES の間隔はこれより十分大きく取ること (既定は 3 千万で、S=128 でも安全)。
#
# usage:
#   CKPT_A=sl_baseline_frozen_v4.pth PREFIX=s21 bash run_paired_eval.sh

set -u
export PYTHONIOENCODING=utf-8

CKPT_A=${CKPT_A:?★ CKPT_A (0 席に座らせる重み) を指定すること}
CKPT_B=${CKPT_B:-sl_baseline_frozen.pth}
SLOTS=${SLOTS:-64}
PER=${PER:-256}                  # 1 slot あたりの半荘数
N=$(( SLOTS * PER ))             # 1 回ぶんの半荘数
BASES=${BASES:-"310260907 340260907 370260907"}
PREFIX=${PREFIX:-pe}
DEVICE=${DEVICE:-dml}

echo "[paired] 開始 $(date '+%F %T')"
echo "[paired] $CKPT_A (0 席)  対  $CKPT_B (1-3 席)"
echo "[paired] 1 回 = ${N} 半荘 x 両者 (slot ${SLOTS} x ${PER}) / 装置 ${DEVICE}"

for f in "$CKPT_A" "$CKPT_B" batched_eval.py paired_rank_test.py; do
  if [ ! -f "$f" ]; then echo "[paired] ★ $f が無い。中止"; exit 1; fi
done
echo "[paired] 前提ファイル 4 点 確認"

# 【物差しの確認を済ませたか】verify_batched_eval.py が通っていない状態で
# 本番を回すと、速いだけの別の物差しで数字を作ってしまう。
if [ ! -f batched_eval_verified.txt ]; then
  echo "[paired] ★ batched_eval_verified.txt が無い。"
  echo "         先に verify_batched_eval.py を通し、その印を作ること。"
  exit 1
fi
echo "[paired] 物差しの突き合わせ済みの印を確認"

run_one() {   # $1=出力CSV $2=重み $3=種
  local out="$1" ckpt="$2" base="$3"
  if [ -f "$out" ]; then
    local have; have=$(wc -l < "$out")
    if [ "$have" -eq $(( N + 1 )) ]; then
      echo "[paired] $out は既に $have 行 (= ${N} 半荘) そろっている。飛ばす"
      return 0
    fi
    echo "[paired] $out は $have 行しかない (期待 $(( N + 1 )))。取り直す"
    rm -f "$out"
  fi
  echo "[paired] --- $out ($ckpt / 種 $base) 開始 $(date '+%F %T')"
  python batched_eval.py --ckpt-a "$ckpt" --ckpt-b "$CKPT_B" \
    --hanchan "$N" --slots "$SLOTS" --eval-seed "$base" \
    --device "$DEVICE" --dump "$out"
  local rc=$?
  if [ "$rc" -ne 0 ]; then echo "[paired] ★ 終了コード $rc ($out)"; return 1; fi
  if [ ! -f "$out" ]; then echo "[paired] ★ 終了コード 0 だが $out が無い"; return 1; fi
  # 【存在は完了ではない】行数まで見る
  local got; got=$(wc -l < "$out")
  if [ "$got" -ne $(( N + 1 )) ]; then
    echo "[paired] ★ $out が $got 行。期待は $(( N + 1 )) 行 (見出し込み)"; return 1
  fi
  echo "[paired] $out 完了 $got 行 $(date '+%F %T')"
  return 0
}

POOL_B=""; POOL_V=""; K=0
for BASE in $BASES; do
  K=$(( K + 1 ))
  B="${PREFIX}_r${K}_b.csv"; V="${PREFIX}_r${K}_a.csv"
  MARK="${PREFIX}_done_r${K}.txt"
  if [ -f "$MARK" ]; then
    echo "[paired] 第 ${K} 回は済み。飛ばす"
  else
    run_one "$B" "$CKPT_B" "$BASE"
    if [ $? -ne 0 ]; then echo "[paired] ★ 第 ${K} 回 基線で中止"; exit 1; fi
    run_one "$V" "$CKPT_A" "$BASE"
    if [ $? -ne 0 ]; then echo "[paired] ★ 第 ${K} 回 変体で中止"; exit 1; fi
    echo "round $K base $BASE n $N done $(date '+%F %T')" > "$MARK"
  fi
  if [ -z "$POOL_B" ]; then POOL_B="$B"; POOL_V="$V";
  else POOL_B="${POOL_B},${B}"; POOL_V="${POOL_V},${V}"; fi
  echo ""
  echo "[paired] ===== 第 ${K} 回まで合算 ====="
  python paired_rank_test.py "$POOL_B" "$POOL_V" --label-base B --label-var A
  if [ $? -ne 0 ]; then echo "[paired] ★ 検定が落ちた"; exit 1; fi
  echo ""
done

python paired_rank_test.py "$POOL_B" "$POOL_V" --label-base B --label-var A \
  > "${PREFIX}_report.txt"
if [ $? -ne 0 ]; then echo "[paired] ★ 最終の検定が落ちた"; exit 1; fi
python rank_breakdown.py "$POOL_B" "$POOL_V" --label-base B --label-var A \
  >> "${PREFIX}_report.txt"

echo "all rounds done $(date '+%F %T')" > "${PREFIX}_done.txt"
echo "[paired] 完了 $(date '+%F %T')  報告は ${PREFIX}_report.txt"
