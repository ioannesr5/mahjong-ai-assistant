#!/usr/bin/env bash
# 第二十三段 篩い段 —— v4 の上で danger λ を振る。
#
# 【なぜ】三つの確認済みの事実が噛み合った:
#   §26  v3 + λ=20 は -0.0331 (独立な 2 副、p=0.0067)。唯一確認された改善。
#   §52  v4 の danger 頭は precision@1 が +0.0100 (z=+4.12) 上がっている。
#   §50  第二十一段の評価は --danger-lambda 0 で走った。**一度も使っていない。**
# 効く旋钮と、鋭くなった信号があって、両者が組み合わされていない。
#
# 【篩いと確認で種を分ける】§24-§26 で確立した約束。
# 篩いで選んだ λ はその牌山に対して有利に決まっているので、
# 同じ牌山で確認すると自分で自分を証明することになる。
# ここは **篩いだけ**。確認は別の種基で別に走らせる。
#
# 【p 値は結論に使わない】篩い段なので、出てくる数字は λ を 1 つ選ぶためだけ。
#
# 【既定値は変えない】--danger-lambda の CLI 既定は 0 のまま。
# ここでは明示的に渡すだけ (仓库の既定の約束)。

set -u
export PYTHONIOENCODING=utf-8

CKPT_A=${CKPT_A:-sl_baseline_frozen_v4.pth}
CKPT_B=${CKPT_B:-sl_baseline_frozen.pth}
PROCS=${PROCS:-8}
SLOTS=${SLOTS:-32}
PER=${PER:-79}
N=$(( PROCS * SLOTS * PER ))      # 20,224
# 【種基 2026-09-10】初版は 2100000000 にしていたが、種の幅 255,000,079 を足すと
# 2^31-1 を超え、環境側の seed*1000003 % (2^31-1) が単射でなくなる
# (別の種が同じ牌山になる)。台本の守衛が起動時に捕まえた。
# 200000000 なら上限に余裕があり、第十九段・第二十一段の使用域とも重ならない。
BASE=${BASE:-200000000}           # 篩い専用の種基
LAMBDAS=${LAMBDAS:-"0 10 20 40"}  # 走る前に固定。結果を見て点を足さない

echo "[s23] 篩い段 開始 $(date '+%F %T')"
echo "[s23] $CKPT_A (0 席) 対 $CKPT_B (1-3 席)"
echo "[s23] 1 档 = ${N} 半荘 / λ = ${LAMBDAS}"

for f in "$CKPT_A" "$CKPT_B" batched_eval.py paired_rank_test.py; do
  if [ ! -f "$f" ]; then echo "[s23] ★ $f が無い。中止"; exit 1; fi
done
if [ ! -f batched_eval_verified.txt ]; then
  echo "[s23] ★ 物差しの突き合わせの印が無い。中止"; exit 1
fi
echo "[s23] 前提 確認: $(cat batched_eval_verified.txt)"

# 種の幅と上限を実算して拒む (第二十段で危うく見逃した)
SPAN=$(( (PROCS * SLOTS - 1) * 1000000 + PER ))
echo "[s23] 種の幅 = ${SPAN} / 種基 ${BASE} -> 最大 $(( BASE + SPAN ))"
if [ $(( BASE + SPAN )) -ge 2147483647 ]; then
  echo "[s23] ★ 2^31-1 を超える。別の種が同じ牌山になりうる。中止"; exit 1
fi

PART_N=$(( SLOTS * PER ))

run_lambda () {
  local lam="$1" stem="s23_lam${1}"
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
    echo "[s23] ★ λ=$lam のどれかが落ちた:"; tail -6 "${stem}_p0.out"; PARTS=""; return 1
  fi
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="${stem}_p${p}.csv"
    if [ ! -f "$out" ]; then echo "[s23] ★ $out が無い"; PARTS=""; return 1; fi
    got=$(wc -l < "$out")
    if [ "$got" -ne $(( PART_N + 1 )) ]; then
      echo "[s23] ★ $out が $got 行 (期待 $(( PART_N + 1 )))"; PARTS=""; return 1
    fi
    p=$(( p + 1 ))
  done
  rm -f ${stem}_p*.out
  PARTS="$list"
  return 0
}

BASE_PARTS=""
for LAM in $LAMBDAS; do
  MARK="s23_lam${LAM}_done.txt"
  echo ""
  echo "[s23] --- λ=${LAM} 開始 $(date '+%T') ---"
  if [ -f "$MARK" ]; then echo "[s23] 済み。断片の行数だけ確かめる"; fi
  run_lambda "$LAM" || { echo "[s23] ★ λ=$LAM で中止"; exit 1; }
  echo "lambda $LAM n $N base $BASE done $(date '+%F %T')" > "$MARK"
  echo "[s23] λ=${LAM} 完了 $(date '+%T')"
  if [ "$LAM" = "0" ]; then
    BASE_PARTS="$PARTS"
  else
    if [ -z "$BASE_PARTS" ]; then
      echo "[s23] ★ λ=0 の結果が無い。比較できない"; exit 1
    fi
    echo "[s23]   λ=0 との対応のある差:"
    python paired_rank_test.py "$BASE_PARTS" "$PARTS" \
      --label-base "lam0" --label-var "lam${LAM}" | sed -n '1,8p'
  fi
done

# 全部通ってから最後に印を書く
echo "screening done $(date '+%F %T')" > s23_screen_done.txt
echo ""
echo "[s23] 篩い段 完了 $(date '+%F %T')"
echo "[s23] 選び方は s23_预登记.md 第二節: λ>0 の三档で平均順位が最も低いもの。"
echo "[s23] 三档とも λ=0 に劣るなら、確認段には進まない。"
