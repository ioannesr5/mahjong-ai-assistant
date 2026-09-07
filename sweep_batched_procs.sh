#!/usr/bin/env bash
# batched_eval.py を K 本並べたときの合計処理能力を測る。
#
# 【なぜ要るか 2026-09-08】slot を振ったら次線形だった:
#   slots=12 -> 1.14 半荘/秒   slots=24 -> 1.71 半荘/秒 (2 倍にして 1.5 倍)
# tick あたりの所要を解くと **固定 10.1 ms + slot あたり 0.43 ms**。
# 後者は環境の駒進め (実測 0.35 ms/決定) で、単一過程では直列になる。
# 外挿すると 1 過程の天井は約 3.4 半荘/秒。
#
# 前向きを GPU に載せた結果 **律速が前向きから環境に移った**。
# bench_eval_share.py が測った「前向きが 98.6%」は CPU の batch=1 での話で、
# 前向きを 10 倍にすればその比率自体が変わる。Amdahl の分母は動く。
#
# 環境の駒進めは過程をまたげば並列になる (本機は 16 物理コア)。
# GPU は 1 本では余っているので、K 本で分け合えば合計は伸びるはず。
# **それを測る。**
#
# 【種】過程ごとに base をずらす。ここは処理能力の測定なので
# 物差しとの突き合わせはしない (それは verify_batched_eval.py が行う)。

set -u
export PYTHONIOENCODING=utf-8

CKPT=${CKPT:-sl_baseline_frozen.pth}
PROCS=${PROCS:-"1 2 4 6 8"}
SLOTS=${SLOTS:-32}
PER=${PER:-8}                    # 1 slot あたりの半荘数
LOG=${LOG:-sweep_procs.log}

N=$(( SLOTS * PER ))             # 1 過程ぶんの半荘数

echo "[procs] 開始 $(date '+%F %T')" | tee "$LOG"
echo "[procs] slot ${SLOTS} x ${PER} = ${N} 半荘 / 1 過程" | tee -a "$LOG"

if [ ! -f "$CKPT" ]; then
  echo "[procs] ★ $CKPT が無い。中止" | tee -a "$LOG"; exit 1
fi

for K in $PROCS; do
  echo "" | tee -a "$LOG"
  echo "--- 過程 ${K} 本  合計 $(( N * K )) 半荘  $(date '+%T') ---" | tee -a "$LOG"
  start=$(date +%s)
  pids=""
  i=0
  while [ "$i" -lt "$K" ]; do
    seed=$(( 500000000 + i * 30000000 ))
    python batched_eval.py --ckpt-a "$CKPT" --hanchan "$N" --slots "$SLOTS" \
      --eval-seed "$seed" --device dml > "procs_k${K}_i${i}.out" 2>&1 &
    pids="$pids $!"
    i=$(( i + 1 ))
  done

  fail=0
  for p in $pids; do
    wait "$p"
    if [ $? -ne 0 ]; then fail=1; fi
  done
  end=$(date +%s)
  el=$(( end - start ))
  if [ "$el" -lt 1 ]; then el=1; fi

  if [ "$fail" -ne 0 ]; then
    echo "  × どれかが落ちた。最後の出力:" | tee -a "$LOG"
    tail -4 "procs_k${K}_i0.out" | tee -a "$LOG"
    continue
  fi

  tot=$(( N * K ))
  # bc に頼らず整数だけで小数 2 桁を出す (この環境に bc が無い場合に備える)
  rate=$(( tot * 100 / el ))
  echo "  合計 ${tot} 半荘 / ${el}s = $(( rate / 100 )).$(printf %02d $(( rate % 100 ))) 半荘/秒" \
    | tee -a "$LOG"
  rm -f procs_k${K}_i*.out
done

echo "" | tee -a "$LOG"
echo "[procs] 完了 $(date '+%F %T')" | tee -a "$LOG"
echo "done $(date '+%F %T')" > sweep_procs_done.txt
