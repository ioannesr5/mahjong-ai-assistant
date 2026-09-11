#!/usr/bin/env bash
# 第二十四段 —— λ=10 を独立な種で複製する。
#
# 【なぜ】§53 の採用は薄い。99% 区間 [-0.01358, -0.00090]、上端はゼロから
# 0.0009 しか離れていない。しかも篩い段で λ=10 が選ばれたときの z は -0.52 で、
# **選択そのものが殆ど雑音**。一度きりの辛勝で「以後の評価すべてに旗を付ける」
# という決定を支えるには足りない。
#
# 【なぜ安いか】第二十一段が両腕を残している (種基 1.0/1.3/1.6e9、各 108,288 半荘):
#   s21_r?_a_p?.csv   v4 @ λ=0   が 0 席
#   s21_r?_b_p?.csv   v3         が 0 席
# 対戦相手席は両方とも同じ凍結 SL。だから **腕を 1 本足すだけ** で
# 対応のある比較が 2 つ得られる。約 3.9 時間。
#
# 【この種は λ について綺麗】λ=10 は 200000000 で選び 500000000 で確認した。
# 1.0/1.3/1.6e9 は第二十一段が v4 対 v3 を測るのに使っただけで、
# **λ の選択にも判定にも一度も関わっていない**。
#
# 【判定】s24_预登记.md 第四節。主たる出力は §53 と **合併** した 99% 区間。
# 本段単独での複製可否は描述であって判据ではない
# (真値 -0.00724 なら単独で z=2.576 に届く確率は約 63%。
#  功効の足りない検定で結論を出すのは第十九段の死区と同じ誤り)。
#
# 【時間方向に 3 分割】第二十三段と同じ理由 —— 機械が勝手に再起動する。
# 141 = 3 x 47 なので 1 回の走りは約 26 分。

set -u
export PYTHONIOENCODING=utf-8

CKPT_A=${CKPT_A:-sl_baseline_frozen_v4.pth}
CKPT_B=${CKPT_B:-sl_baseline_frozen.pth}
LAM=${LAM:-10}
PROCS=${PROCS:-8}
SLOTS=${SLOTS:-32}
PER=${PER:-141}                   # 第二十一段と同一。ここを変えると種の集合がずれる
BASES=${BASES:-"1000000000 1300000000 1600000000"}
CHUNKS=${CHUNKS:-3}

PART_N=$(( SLOTS * PER ))         # 1 過程 1 回ぶん 4,512
CHUNK_PER=$(( PER / CHUNKS ))
CHUNK_N=$(( SLOTS * CHUNK_PER ))  # 1 走り 1,504
WANT_N=108288                     # 3 回 x 8 過程 x 4,512

echo "[s24] 開始 $(date '+%F %T')"
echo "[s24] $CKPT_A (0 席, λ=${LAM}) 対 $CKPT_B (1-3 席)"
echo "[s24] 種基 ${BASES} / 1 回 $(( PROCS * PART_N )) 半荘 / 合計 ${WANT_N}"

if [ $(( CHUNKS * CHUNK_PER )) -ne "$PER" ]; then
  echo "[s24] ★ PER=${PER} が CHUNKS=${CHUNKS} で割り切れない。中止"; exit 1
fi
echo "[s24] 分割: ${CHUNKS} x (idx ${CHUNK_PER} 個) / 1 走り ${CHUNK_N} 半荘"

for f in "$CKPT_A" "$CKPT_B" batched_eval.py paired_rank_test.py \
         rank_breakdown.py check_arm_rows.py s24_pool.py; do
  if [ ! -f "$f" ]; then echo "[s24] ★ $f が無い。中止"; exit 1; fi
done
for m in batched_eval_verified.txt idx_offset_verified.txt; do
  if [ ! -f "$m" ]; then echo "[s24] ★ 物差しの印 $m が無い。中止"; exit 1; fi
done

# 【比較相手が揃っているか先に見る】腕を 3.9 時間走らせてから
# 「比べる相手が欠けていた」と気付くのは高い。
A21=$(ls s21_r?_a_p?.csv 2>/dev/null | paste -sd,)
B21=$(ls s21_r?_b_p?.csv 2>/dev/null | paste -sd,)
python check_arm_rows.py "$A21" --want "$WANT_N" || { echo "[s24] ★ s21 の a 腕が不完全"; exit 1; }
python check_arm_rows.py "$B21" --want "$WANT_N" || { echo "[s24] ★ s21 の b 腕が不完全"; exit 1; }
echo "[s24] 前提 確認"

# 種の幅と上限、および種基どうしが重ならないこと
SPAN=$(( (PROCS * SLOTS - 1) * 1000000 + PER ))
echo "[s24] 種の幅 = ${SPAN}"
for B in $BASES; do
  if [ $(( B + SPAN )) -ge 2147483647 ]; then
    echo "[s24] ★ 種基 $B + 幅 が 2^31-1 を超える。中止"; exit 1
  fi
done
PREV=""
for B in $BASES; do
  if [ -n "$PREV" ] && [ $(( B - PREV )) -le "$SPAN" ]; then
    echo "[s24] ★ 種基 $PREV と $B の間隔が幅 ${SPAN} 以下。重なる。中止"; exit 1
  fi
  PREV="$B"
done
echo "[s24] 種域の上限と重なりなしを確認"

# 【断片名は決め打ちなので一覧は先に作る】走らせる前に作っておけば、
# 再試行で同じ名前を二度足す事故が起きない。
LIST=""
K=0
for BASE in $BASES; do
  K=$(( K + 1 ))
  c=0
  while [ "$c" -lt "$CHUNKS" ]; do
    p=0
    while [ "$p" -lt "$PROCS" ]; do
      f="s24_lam${LAM}_r${K}_p${p}_c${c}.csv"
      if [ -z "$LIST" ]; then LIST="$f"; else LIST="${LIST},$f"; fi
      p=$(( p + 1 ))
    done
    c=$(( c + 1 ))
  done
done

# $1=回 $2=種基 $3=塊。既に行数の合う断片は飛ばすので、
# 再試行では **落ちた断片だけ** が走る。
run_chunk () {
  local kk="$1" base="$2" cc="$3"
  local ioff=$(( cc * CHUNK_PER ))
  local pids="" p off out rc got
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="s24_lam${LAM}_r${kk}_p${p}_c${cc}.csv"
    if [ -f "$out" ] && [ "$(wc -l < "$out")" -eq $(( CHUNK_N + 1 )) ]; then
      p=$(( p + 1 )); continue
    fi
    rm -f "$out"
    off=$(( p * SLOTS ))
    python batched_eval.py --ckpt-a "$CKPT_A" --ckpt-b "$CKPT_B" \
      --hanchan "$CHUNK_N" --slots "$SLOTS" --slot-offset "$off" \
      --idx-offset "$ioff" \
      --eval-seed "$base" --device dml --danger-lambda "$LAM" \
      --dump "$out" > "s24_r${kk}_p${p}_c${cc}.out" 2>&1 &
    pids="$pids $!"
    p=$(( p + 1 ))
  done
  if [ -n "$pids" ]; then
    echo "[s24]   第 ${kk} 回 塊 ${cc} (idx ${ioff}..$(( ioff + CHUNK_PER - 1 ))) 開始 $(date '+%T')"
    rc=0
    for q in $pids; do wait "$q" || rc=1; done
    if [ "$rc" -ne 0 ]; then
      # 【tail の書き方に注意 2026-09-11】`tail -6 a b c` は複数ファイルだと
      # "option used in invalid context" で落ちる。初版がこれで、
      # **本当の失敗理由を隠してしまった** (実際は DML への .to() が
      # 起動時に落ちていた)。-n を付ければ複数ファイルでも通る。
      echo "[s24]   ★ 第 ${kk} 回 塊 ${cc} のどれかが落ちた。各断片の末尾:"
      for f in s24_r${kk}_p*_c${cc}.out; do
        echo "   --- $f ---"; tail -n 4 "$f"
      done
      return 1
    fi
  fi
  p=0
  while [ "$p" -lt "$PROCS" ]; do
    out="s24_lam${LAM}_r${kk}_p${p}_c${cc}.csv"
    if [ ! -f "$out" ]; then echo "[s24]   ★ $out が無い"; return 1; fi
    got=$(wc -l < "$out")
    if [ "$got" -ne $(( CHUNK_N + 1 )) ]; then
      echo "[s24]   ★ $out が $got 行 (期待 $(( CHUNK_N + 1 )))"; return 1
    fi
    p=$(( p + 1 ))
  done
  rm -f s24_r${kk}_p*_c${cc}.out
  return 0
}

# 【なぜ再試行を入れるか 2026-09-11】第 3 回 塊 0 で、8 本のうち 1 本だけが
# 起動時に DirectML への .to() で落ちた (他の 7 本は完走)。
# 一過性の 1 本のために 4 時間の作業を全部止めるのは高い。
# 上限 2 回。既に書けている断片は飛ばすので、再試行は落ちた分だけ走る。
TRIES=${TRIES:-2}

K=0
for BASE in $BASES; do
  K=$(( K + 1 ))
  echo ""
  echo "[s24] ===== 第 ${K} 回 (種基 ${BASE}) $(date '+%T') ====="
  c=0
  while [ "$c" -lt "$CHUNKS" ]; do
    t=1
    while : ; do
      if run_chunk "$K" "$BASE" "$c"; then
        echo "[s24]   第 ${K} 回 塊 ${c} 完了 $(date '+%T')"
        break
      fi
      if [ "$t" -ge "$TRIES" ]; then
        echo "[s24] ★ 第 ${K} 回 塊 ${c} が ${TRIES} 回とも失敗。中止"
        exit 1
      fi
      echo "[s24]   ${t} 回目が失敗。30 秒待って残りだけ再試行する"
      sleep 30
      t=$(( t + 1 ))
    done
    c=$(( c + 1 ))
  done
done

echo ""
echo "[s24] 腕ぜんたいの総量と種の重複を見る"
python check_arm_rows.py "$LIST" --want "$WANT_N" || { echo "[s24] ★ 総量が合わない"; exit 1; }

echo ""
echo "[s24] ===== 主: λ=10 対 λ=0 (第二十一段 a 腕と同一牌山) ====="
python paired_rank_test.py "$A21" "$LIST" --label-base "lam0" --label-var "lam10" \
  | tee s24_report.txt
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "[s24] ★ 検定が落ちた"; exit 1; fi

echo "" >> s24_report.txt
echo "===== 副 (記帳): v4@λ=10 対 v3 =====" >> s24_report.txt
python paired_rank_test.py "$B21" "$LIST" --label-base "v3" --label-var "v4lam10" \
  >> s24_report.txt

echo "" >> s24_report.txt
python rank_breakdown.py "$A21" "$LIST" --label-base "lam0" --label-var "lam10" \
  >> s24_report.txt

echo ""
echo "[s24] ===== 合併 (予め登録した主判定) ====="
python s24_pool.py "$A21" "$LIST" | tee -a s24_report.txt

echo "replicate done $(date '+%F %T')" > s24_done.txt
echo "[s24] 完了 $(date '+%F %T')  報告は s24_report.txt"
echo "[s24] 判定は s24_预登记.md 第四節。既定は「λ=0 に戻す」。"
