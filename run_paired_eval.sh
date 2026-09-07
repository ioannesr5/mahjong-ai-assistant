#!/usr/bin/env bash
# 2 つの重みを同じ牌山で戦わせ、対応のある順位差を出す。汎用の実行係。
#
# 【stage19_eval.sh との違い】あちらは rl_ppo_trainer.py の
# multiprocessing 経路 (CPU / 1 手ずつ batch=1 / 12 過程) を呼んでいた。
# こちらは batched_eval.py を **K 過程 x S slot** で呼ぶ。
#
# 【なぜ K 過程なのか 2026-09-08】実測 (第二十段):
#   1 過程で slot を増やす:  12->1.14  32->1.82  64->2.59  128->2.94 半荘/秒
#     -> 約 3.0 で頭打ち。tick あたり「固定 9.5ms + slot あたり 0.48ms」で、
#        後者は環境の駒進め。単一過程では直列になる。
#   過程を並べる (32 slot 固定): 1->2.01  2->3.79  4->5.44  6->6.62  8->7.67
#     -> 環境は過程をまたげば並列になる (16 物理コア)。GPU は 1 本では余る。
# 現行の 0.538 半荘/秒 に対し 8 過程で 14.3 倍。
#
# 【種の割り当て】種 = base + slot_id*1e6 + idx。
# 過程 p は slot_id を [p*S, (p+1)*S) 担当する (--slot-offset)。
# 全過程を合わせると slot_id 0..K*S-1 を隙間なく覆うので、
# 種の集合は「1 過程 x K*S slot」と完全に同じになる。
# 割り当てを誤って重なった場合は paired_rank_test.py が
# **種の重複** として落とす (黙って SE を小さく見せない)。
#
# 【CSV は繋げない】paired_rank_test.py も rank_breakdown.py も
# カンマ区切りで複数の CSV を取れる。繋ぐ処理を挟むと、そこが
# 新しい壊れどころになる。
#
# usage:
#   CKPT_A=sl_baseline_frozen_v4.pth PREFIX=s21 bash run_paired_eval.sh

set -u
export PYTHONIOENCODING=utf-8

CKPT_A=${CKPT_A:?★ CKPT_A (0 席に座らせる重み) を指定すること}
CKPT_B=${CKPT_B:-sl_baseline_frozen.pth}
PROCS=${PROCS:-8}
SLOTS=${SLOTS:-32}               # 1 過程あたりの slot 数
PER=${PER:-53}                   # 1 slot あたりの半荘数
N=$(( PROCS * SLOTS * PER ))     # 1 回ぶんの半荘数
# 【間隔に注意 2026-09-08】種 = base + slot_id*1e6 + idx。
# slot_id は 0..PROCS*SLOTS-1 なので、1 つの base が使う幅は
# (PROCS*SLOTS-1)*1e6 + PER。8x32 なら 2 億 5500 万。
# 既定を 3000 万間隔にしていたら **回をまたいで種が重なる**ところだった。
# 下で実際に幅を計算して確かめる。
# 上限にも注意: 環境は seed*1000003 % (2^31-1) に潰す。この写像が単射なのは
# 種が 2,147,483,647 未満のときだけなので、base+幅 がそれを超えてはいけない。
BASES=${BASES:-"1000000000 1300000000 1600000000"}
PREFIX=${PREFIX:-pe}
DEVICE=${DEVICE:-dml}

echo "[paired] 開始 $(date '+%F %T')"
echo "[paired] $CKPT_A (0 席)  対  $CKPT_B (1-3 席)"
echo "[paired] 1 回 = ${N} 半荘 x 両者  (${PROCS} 過程 x ${SLOTS} slot x ${PER}) / ${DEVICE}"

for f in "$CKPT_A" "$CKPT_B" batched_eval.py paired_rank_test.py rank_breakdown.py; do
  if [ ! -f "$f" ]; then echo "[paired] ★ $f が無い。中止"; exit 1; fi
done
echo "[paired] 前提ファイル 5 点 確認"

# 【物差しの確認を済ませたか】突き合わせ前に本番を回すと
# 「速いだけの別の物差し」で数字を作ってしまう。
if [ ! -f batched_eval_verified.txt ]; then
  echo "[paired] ★ batched_eval_verified.txt が無い。"
  echo "         先に verify_batched_eval.py を通すこと。"
  exit 1
fi
echo "[paired] 物差しの突き合わせ済み: $(cat batched_eval_verified.txt)"

# --- 種が回をまたいで重ならないか、実際に計算して確かめる -------------------
# 重なると同じ牌山を 2 回数えることになり、独立な標本が増えたように見えて
# SE を過小評価する。paired_rank_test.py も重複を弾くが、
# 4 時間走らせてから弾かれても遅い。ここで先に落とす。
SPAN=$(( (PROCS * SLOTS - 1) * 1000000 + PER ))
echo "[paired] 1 つの種基が使う幅 = ${SPAN}"
PREV=""
for B in $BASES; do
  if [ $(( B + SPAN )) -ge 2147483647 ]; then
    echo "[paired] ★ 種 $B + 幅 $SPAN が 2^31-1 を超える。"
    echo "         環境は seed*1000003 %% (2^31-1) に潰すので、"
    echo "         これを超えると別の種が同じ牌山になりうる。中止"
    exit 1
  fi
  if [ -n "$PREV" ]; then
    GAP=$(( B - PREV ))
    if [ "$GAP" -le "$SPAN" ]; then
      echo "[paired] ★ 種基の間隔 $GAP が幅 $SPAN 以下。回をまたいで種が重なる。中止"
      exit 1
    fi
  fi
  PREV=$B
done
echo "[paired] 種基の間隔 確認 (重なりなし)"

PART_N=$(( SLOTS * PER ))        # 1 過程ぶんの半荘数

# $1=出力の接頭辞 $2=重み $3=種   -> 大域変数 PARTS にカンマ区切りで返す
run_one() {
  local stem="$1" ckpt="$2" base="$3"
  local list="" p off out pids rc got
  pids=""
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="${stem}_p${p}.csv"
    if [ -z "$list" ]; then list="$out"; else list="${list},${out}"; fi
    if [ -f "$out" ] && [ "$(wc -l < "$out")" -eq $(( PART_N + 1 )) ]; then
      echo "[paired]   $out は済み ($(wc -l < "$out") 行)。飛ばす"
      p=$(( p + 1 )); continue
    fi
    rm -f "$out"
    off=$(( p * SLOTS ))
    python batched_eval.py --ckpt-a "$ckpt" --ckpt-b "$CKPT_B" \
      --hanchan "$PART_N" --slots "$SLOTS" --slot-offset "$off" \
      --eval-seed "$base" --device "$DEVICE" --dump "$out" \
      > "${stem}_p${p}.out" 2>&1 &
    pids="$pids $!"
    p=$(( p + 1 ))
  done

  rc=0
  for q in $pids; do
    wait "$q" || rc=1
  done
  if [ "$rc" -ne 0 ]; then
    echo "[paired] ★ どれかの過程が落ちた。最後の出力:"
    tail -6 "${stem}_p0.out"
    PARTS=""; return 1
  fi

  # 【存在は完了ではない】各断片の行数まで見る
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="${stem}_p${p}.csv"
    if [ ! -f "$out" ]; then echo "[paired] ★ $out が無い"; PARTS=""; return 1; fi
    got=$(wc -l < "$out")
    if [ "$got" -ne $(( PART_N + 1 )) ]; then
      echo "[paired] ★ $out が $got 行 (期待 $(( PART_N + 1 )))"; PARTS=""; return 1
    fi
    p=$(( p + 1 ))
  done
  rm -f ${stem}_p*.out
  PARTS="$list"
  return 0
}

POOL_B=""; POOL_A=""; K=0
for BASE in $BASES; do
  K=$(( K + 1 ))
  MARK="${PREFIX}_done_r${K}.txt"
  BSTEM="${PREFIX}_r${K}_b"; ASTEM="${PREFIX}_r${K}_a"

  echo ""
  echo "[paired] ===== 第 ${K} 回 (種 $BASE) $(date '+%T') ====="
  if [ -f "$MARK" ]; then
    echo "[paired] 済み。断片の行数だけ確かめる"
  fi

  run_one "$BSTEM" "$CKPT_B" "$BASE" || { echo "[paired] ★ 基線で中止"; exit 1; }
  BPARTS="$PARTS"
  run_one "$ASTEM" "$CKPT_A" "$BASE" || { echo "[paired] ★ 変体で中止"; exit 1; }
  APARTS="$PARTS"

  echo "round $K base $BASE n $N done $(date '+%F %T')" > "$MARK"

  if [ -z "$POOL_B" ]; then POOL_B="$BPARTS"; POOL_A="$APARTS";
  else POOL_B="${POOL_B},${BPARTS}"; POOL_A="${POOL_A},${APARTS}"; fi

  echo ""
  echo "[paired] ----- 第 ${K} 回まで合算 -----"
  python paired_rank_test.py "$POOL_B" "$POOL_A" --label-base B --label-var A
  if [ $? -ne 0 ]; then echo "[paired] ★ 検定が落ちた"; exit 1; fi
done

python paired_rank_test.py "$POOL_B" "$POOL_A" --label-base B --label-var A \
  > "${PREFIX}_report.txt"
if [ $? -ne 0 ]; then echo "[paired] ★ 最終の検定が落ちた"; exit 1; fi
python rank_breakdown.py "$POOL_B" "$POOL_A" --label-base B --label-var A \
  >> "${PREFIX}_report.txt"
if [ $? -ne 0 ]; then echo "[paired] ★ 付帯記述が落ちた"; exit 1; fi

echo "all rounds done $(date '+%F %T')" > "${PREFIX}_done.txt"
echo "[paired] 完了 $(date '+%F %T')  報告は ${PREFIX}_report.txt"
