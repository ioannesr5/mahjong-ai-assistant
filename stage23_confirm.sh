#!/usr/bin/env bash
# 第二十三段 確認段 —— 篩いで選ばれた λ* を、**新しい種** で λ=0 と突き合わせる。
#
# 【篩いの結果 (結論としては引かない)】
#   λ=0  2.4687 / λ=10 2.4658 / λ=20 2.4697 / λ=40 2.5078
#   予め登録した選び方 (λ>0 で平均順位が最も低いもの) により λ*=10。
#
# 【なぜ種を変えるか】篩いで選んだ λ はその牌山に対して有利に決まっている。
# 同じ牌山で確認すれば自分で自分を証明することになる (§24-§26 の約束)。
# 篩い 200000000 に対し、ここは 500000000。幅 255,000,141 なので重ならない。
#
# 【規模】予め登録したとおり 1 腕 108,288 半荘 (8 過程 x 32 slot x 141)。
# 篩いで測れた SD(差)=0.79 ならこの n で 99% 半幅は約 0.0062 になり、
# 予め登録した目標 0.010 を上回る精度が出る。
# **n は縮めない。** 予め登録した値のまま超過達成するほうが、
# 分散を見てから縮めるより説明が要らない。
#
# 【判定】s23_预登记.md 第三節。主たる出力は 99% 区間。
# 方向 (ゼロを跨ぐか) と大きさ (±0.02 に収まるか) を別々に答える。
# 採用は方向のみに依存し、**未定または弱いなら λ=0 のまま** (既定は現状維持)。

set -u
export PYTHONIOENCODING=utf-8

CKPT_A=${CKPT_A:-sl_baseline_frozen_v4.pth}
CKPT_B=${CKPT_B:-sl_baseline_frozen.pth}
PROCS=${PROCS:-8}
SLOTS=${SLOTS:-32}
# 【PER の値に注意 2026-09-10】第二十一段の 108,288 は 3 回 x 36,096 の合計で、
# 1 回ぶんが PER=141 だった。それをそのまま持ってくると 1 腕 36,096 ——
# **予め登録した数の 1/3** になる。ここは 1 回で回しきるので PER=423。
# 起動時のログで 1 腕の半荘数を必ず読むこと (この誤りはそこで見つけた)。
PER=${PER:-423}
N=$(( PROCS * SLOTS * PER ))      # 8 x 32 x 423 = 108,288 (予め登録した値)
BASE=${BASE:-500000000}           # 確認専用。篩い (200000000) と重ならない
LAM_STAR=${LAM_STAR:-10}

echo "[s23c] 確認段 開始 $(date '+%F %T')"
echo "[s23c] $CKPT_A (0 席) 対 $CKPT_B (1-3 席)"
echo "[s23c] λ*=${LAM_STAR} 対 λ=0 / 1 腕 ${N} 半荘 / 種基 ${BASE}"

# 【予め登録した規模と一致するか】ここで落とせば、1/3 の標本で
# 7 時間走らせてから気付く事故を防げる。
WANT_N=108288
if [ "$N" -ne "$WANT_N" ]; then
  echo "[s23c] ★ 1 腕 ${N} 半荘。予め登録した ${WANT_N} と違う。中止"
  echo "        PROCS x SLOTS x PER = ${PROCS} x ${SLOTS} x ${PER}"
  exit 1
fi
echo "[s23c] 規模 確認 ${N} = 予め登録した値"

for f in "$CKPT_A" "$CKPT_B" batched_eval.py paired_rank_test.py rank_breakdown.py; do
  if [ ! -f "$f" ]; then echo "[s23c] ★ $f が無い。中止"; exit 1; fi
done
if [ ! -f batched_eval_verified.txt ]; then
  echo "[s23c] ★ 物差しの突き合わせの印が無い。中止"; exit 1
fi
if [ ! -f s23_screen_done.txt ]; then
  echo "[s23c] ★ 篩い段が完了していない。中止"; exit 1
fi
echo "[s23c] 前提 確認"

SPAN=$(( (PROCS * SLOTS - 1) * 1000000 + PER ))
echo "[s23c] 種の幅 = ${SPAN} / 最大 $(( BASE + SPAN ))"
if [ $(( BASE + SPAN )) -ge 2147483647 ]; then
  echo "[s23c] ★ 2^31-1 を超える。中止"; exit 1
fi
# 篩い段の種域と重ならないこと (自分で自分を証明しないため)
SCREEN_BASE=200000000
SCREEN_SPAN=$(( (PROCS * SLOTS - 1) * 1000000 + 79 ))
if [ "$BASE" -le $(( SCREEN_BASE + SCREEN_SPAN )) ] && [ $(( BASE + SPAN )) -ge "$SCREEN_BASE" ]; then
  echo "[s23c] ★ 篩い段の種域と重なる。中止"; exit 1
fi
echo "[s23c] 篩い段の種域と重ならないことを確認"

PART_N=$(( SLOTS * PER ))

run_arm () {   # $1=λ
  local lam="$1" stem="s23c_lam${1}"
  local p off out pids rc got list=""
  pids=""
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="${stem}_p${p}.csv"
    if [ -z "$list" ]; then list="$out"; else list="${list},${out}"; fi
    if [ -f "$out" ] && [ "$(wc -l < "$out")" -eq $(( PART_N + 1 )) ]; then
      p=$(( p + 1 )); continue
    fi
    rm -f "$out"
    off=$(( p * SLOTS ))
    python batched_eval.py --ckpt-a "$CKPT_A" --ckpt-b "$CKPT_B" \
      --hanchan "$PART_N" --slots "$SLOTS" --slot-offset "$off" \
      --eval-seed "$BASE" --device dml --danger-lambda "$lam" \
      --dump "$out" > "${stem}_p${p}.out" 2>&1 &
    pids="$pids $!"
    p=$(( p + 1 ))
  done
  rc=0
  for q in $pids; do wait "$q" || rc=1; done
  if [ "$rc" -ne 0 ]; then
    echo "[s23c] ★ λ=$lam のどれかが落ちた:"; tail -6 "${stem}_p0.out"; PARTS=""; return 1
  fi
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="${stem}_p${p}.csv"
    if [ ! -f "$out" ]; then echo "[s23c] ★ $out が無い"; PARTS=""; return 1; fi
    got=$(wc -l < "$out")
    if [ "$got" -ne $(( PART_N + 1 )) ]; then
      echo "[s23c] ★ $out が $got 行 (期待 $(( PART_N + 1 )))"; PARTS=""; return 1
    fi
    p=$(( p + 1 ))
  done
  rm -f ${stem}_p*.out
  PARTS="$list"
  return 0
}

echo ""
echo "[s23c] --- λ=0 開始 $(date '+%T') ---"
run_arm 0 || { echo "[s23c] ★ λ=0 で中止"; exit 1; }
P0="$PARTS"
echo "[s23c] λ=0 完了 $(date '+%T')"

echo ""
echo "[s23c] --- λ=${LAM_STAR} 開始 $(date '+%T') ---"
run_arm "$LAM_STAR" || { echo "[s23c] ★ λ=${LAM_STAR} で中止"; exit 1; }
PS="$PARTS"
echo "[s23c] λ=${LAM_STAR} 完了 $(date '+%T')"

echo ""
echo "[s23c] ===== 確認段の結果 ====="
python paired_rank_test.py "$P0" "$PS" --label-base "lam0" --label-var "lam${LAM_STAR}" \
  | tee s23c_report.txt
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "[s23c] ★ 検定が落ちた"; exit 1; fi
python rank_breakdown.py "$P0" "$PS" --label-base "lam0" --label-var "lam${LAM_STAR}" \
  >> s23c_report.txt

echo "confirm done $(date '+%F %T')" > s23c_done.txt
echo "[s23c] 完了 $(date '+%F %T')  報告は s23c_report.txt"
echo "[s23c] 判定は s23_预登记.md 第三節。既定は「λ=0 のまま」。"
