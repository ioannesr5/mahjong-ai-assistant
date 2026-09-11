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
# 【時間方向に 3 分割する 2026-09-10】初回の λ=10 腕は 40% まで進んだところで
# **機械が勝手に再起動して** 消えた (Kernel-Power 109 が 09:30/09:31/09:32 の
# 三回、最終起動 09:32:25。worker の出力は 09:28 で綺麗に途切れ、traceback 無し)。
# 自動再起動は切らない方針なので、減らせるのは「1 回に賭ける量」だけ。
# 断片は最後まで走ってから CSV を書くので、1 断片 = 失う量。
# --idx-offset で 141 x 3 に割ると 1 回あたり約 1.3 時間になる。
# **種の集合は 423 を一息に回したのと完全に同じ** (verify_idx_offset.py で
# 逐行一致を確認済み。守衛が落ちることも先に見た)。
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
if [ ! -f idx_offset_verified.txt ]; then
  echo "[s23c] ★ --idx-offset の突き合わせの印が無い。中止"; exit 1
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

PART_N=$(( SLOTS * PER ))        # 1 過程が受け持つ総量 13,536

# 時間方向の分割。CHUNKS x CHUNK_PER = PER でなければならない。
CHUNKS=${CHUNKS:-3}
CHUNK_PER=$(( PER / CHUNKS ))
if [ $(( CHUNKS * CHUNK_PER )) -ne "$PER" ]; then
  echo "[s23c] ★ PER=${PER} が CHUNKS=${CHUNKS} で割り切れない。"
  echo "        割り切れないと idx に隙間か重なりが出る。中止"; exit 1
fi
CHUNK_N=$(( SLOTS * CHUNK_PER )) # 1 回の走りで書く量 4,512
echo "[s23c] 分割: ${CHUNKS} x (idx ${CHUNK_PER} 個) / 1 走り ${CHUNK_N} 半荘"

run_arm () {   # $1=λ
  local lam="$1" stem="s23c_lam${1}"
  local p c off ioff out pids rc got list="" need=""

  # 【旧形式の断片は捨てない】初回に 13,536 行で書き切れた過程がある
  # (λ=0 腕は 8 本とも揃っている)。分割に変えたからといって
  # 3.8 時間ぶんを捨てて回し直す理由は無い。種の集合は同じ。
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="${stem}_p${p}.csv"
    if [ -f "$out" ] && [ "$(wc -l < "$out")" -eq $(( PART_N + 1 )) ]; then
      if [ -z "$list" ]; then list="$out"; else list="${list},${out}"; fi
    else
      rm -f "$out"
      need="$need $p"
    fi
    p=$(( p + 1 ))
  done
  if [ -n "$need" ]; then
    echo "[s23c]   λ=$lam: 走らせる過程 =$need"
  else
    echo "[s23c]   λ=$lam: 8 過程とも旧形式で揃っている。走らせない"
  fi

  c=0
  while [ "$c" -lt "$CHUNKS" ] && [ -n "$need" ]; do
    ioff=$(( c * CHUNK_PER ))
    pids=""
    for p in $need; do
      out="${stem}_p${p}_c${c}.csv"
      if [ -z "$list" ]; then list="$out"; else list="${list},${out}"; fi
      if [ -f "$out" ] && [ "$(wc -l < "$out")" -eq $(( CHUNK_N + 1 )) ]; then
        continue
      fi
      rm -f "$out"
      off=$(( p * SLOTS ))
      python batched_eval.py --ckpt-a "$CKPT_A" --ckpt-b "$CKPT_B" \
        --hanchan "$CHUNK_N" --slots "$SLOTS" --slot-offset "$off" \
        --idx-offset "$ioff" \
        --eval-seed "$BASE" --device dml --danger-lambda "$lam" \
        --dump "$out" > "${stem}_p${p}_c${c}.out" 2>&1 &
      pids="$pids $!"
    done
    if [ -n "$pids" ]; then
      echo "[s23c]   λ=$lam 塊 ${c} (idx ${ioff}..$(( ioff + CHUNK_PER - 1 ))) 開始 $(date '+%T')"
      rc=0
      for q in $pids; do wait "$q" || rc=1; done
      if [ "$rc" -ne 0 ]; then
        # 【tail の書き方 2026-09-11】`tail -6 a b c` は複数ファイルだと
        # "option used in invalid context" で落ち、**本当の失敗理由を隠す**。
        # 第二十四段でこれに当たった。-n を付ければ複数でも通る。
        echo "[s23c] ★ λ=$lam 塊 ${c} のどれかが落ちた。各断片の末尾:"
        for f in ${stem}_p*_c${c}.out; do
          echo "   --- $f ---"; tail -n 4 "$f"
        done
        PARTS=""; return 1
      fi
      echo "[s23c]   λ=$lam 塊 ${c} 完了 $(date '+%T')"
    fi
    # 塊ごとに行数を確かめる。ここで落とせば次の塊を無駄に回さない
    for p in $need; do
      out="${stem}_p${p}_c${c}.csv"
      if [ ! -f "$out" ]; then echo "[s23c] ★ $out が無い"; PARTS=""; return 1; fi
      got=$(wc -l < "$out")
      if [ "$got" -ne $(( CHUNK_N + 1 )) ]; then
        echo "[s23c] ★ $out が $got 行 (期待 $(( CHUNK_N + 1 )))"; PARTS=""; return 1
      fi
    done
    rm -f ${stem}_p*_c${c}.out
    c=$(( c + 1 ))
  done

  # 【腕ぜんたいの総量を数え直す】断片の数え方を変えたので、
  # 「期待どおりの行数の断片が揃った」だけでは足りない。
  # 実際に足して 108,288 になることと、種に重複が無いことを見る。
  python check_arm_rows.py "$list" --want "$N" || { PARTS=""; return 1; }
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
