#!/usr/bin/env bash
# 第三十段 —— 特徴量 v2 の試走。予め登録: s30_预登记.md
#
# 流れ: data_v2p の完成確認 -> 全行の対応確認 -> s30v2 / s30v1b の学習 -> 3 組の対比較 -> 判定
#       -> 判定が ADOPT なら data_v5 を v2 で構築 (使用者の指示「1、2、3 開始」の 3 番目)
#
# 一時停止: touch sl_stop.flag (学習器が保存して抜ける)。この台本は終了コード 3 を返す。
#           v5 の構築中なら touch build_stop.flag。どちらも同じ `bash stage30_pilot.sh` で再開。
#
# 【完了の判定は s18_finished.py】学習器は一時停止でも終了コード 0 を返す (§59、2026-09-01 の事故)。
# ログの終わり方と最後の step で「本当に終わったか」を決める。

set -u
export PYTHONIOENCODING=utf-8
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
OUT=experiments/s30
mkdir -p "$OUT"

STEPS=97656
RECIPE="--dropout 0.05 --value-classes 4 --lambda-dealin 0.3 --lambda-outcome 0.3"
COMMON="--max-steps $STEPS --epochs 3 --val-interval 3000 --val-samples 30000 --patience 999 $RECIPE"

echo "=== 第三十段 開始 $(date '+%F %T') ==="

# ---- 閂 1: データ -------------------------------------------------------------
for d in data_v4 data_v2p; do
  if ! $PY dataset_ready.py "$d" > /dev/null 2>&1; then
    echo "★ $d が完成していない。中止"; exit 1
  fi
done
if [ ! -f sl_baseline_frozen_s22spat.pth ]; then echo "★ A 腕 s22spat の重みが無い。中止"; exit 1; fi
if [ -e sl_stop.flag ]; then echo "★ sl_stop.flag が残っている。消してから始めること"; exit 1; fi

# ---- 閂 2: 全行の対応 (一度通れば印を置く) --------------------------------------
if [ ! -f "$OUT/align_ok.txt" ]; then
  echo "=== data_v4 と data_v2p の全行対応を確認 $(date '+%T') ==="
  $PY -u verify_v2p_alignment.py --a data_v4 --b data_v2p | tee "$OUT/align.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "★ 行が対応しない。中止"; exit 1; fi
  date '+%F %T' > "$OUT/align_ok.txt"
fi

run () {
  tag="$1"; shift
  log="$OUT/${tag}.log"
  if [ -f "$OUT/done_${tag}.txt" ]; then
    echo "=== $tag は完了済み。飛ばす ==="; return 0
  fi
  echo "=== $tag 開始/再開 $(date '+%F %T')  旗: $* ==="
  echo "===== 起動 $(date '+%F %T') =====" >> "$log"
  $PY -u supervised_trainer.py --tag "$tag" $COMMON "$@" >> "$log" 2>&1 &
  pid=$!

  # 閂 3: ヘッダの総ステップを数値で照合 (追記ログなので最後の起動分を見る)
  got_n=""
  for i in $(seq 1 60); do
    got_n=$(tr '\r' '\n' < "$log" | awk '/===== 起動/{s=""} /総ステップ/{s=$0} END{print s}' \
            | sed -n 's/.*総ステップ = \([0-9,]*\).*/\1/p' | tr -d ',')
    [ -n "$got_n" ] && break
    if ! kill -0 $pid 2>/dev/null; then break; fi
    sleep 15
  done
  if [ "$got_n" != "$STEPS" ]; then
    echo "★ $tag の総ステップが $STEPS ではなく '$got_n'。"
    if kill -0 $pid 2>/dev/null; then
      echo "  学習器を目印ファイルで止める (保存してから終わる)"
      touch sl_stop.flag
    fi
    wait $pid
    tr '\r' '\n' < "$log" | grep -a -v "it/s\]$" | tail -15
    return 1
  fi
  echo "    予算の確認 合格 ($got_n 歩)"

  wait $pid
  rc=$?
  tr '\r' '\n' < "$log" | grep -a "samples/s\]" | tail -1
  if [ $rc -eq 3 ]; then
    echo "=== $tag は一時停止した (終了コード 3)。再開は bash stage30_pilot.sh ==="
    return 3
  fi
  if [ $rc -ne 0 ]; then
    echo "★ $tag が終了コード $rc で落ちた"
    tr '\r' '\n' < "$log" | grep -a -v "it/s\]$" | tail -20
    return 1
  fi
  $PY s18_finished.py "$log" "$STEPS"
  fin=$?
  if [ $fin -eq 1 ]; then
    echo "=== $tag は一時停止した。再開は bash stage30_pilot.sh ==="
    return 3
  fi
  if [ $fin -ne 0 ]; then echo "★ 完了判定が使えない (終了コード $fin)"; return 1; fi
  if [ ! -f "sl_baseline_frozen_${tag}.pth" ]; then
    echo "★ $tag の重みが書かれていない"; return 1
  fi
  date '+%F %T' > "$OUT/done_${tag}.txt"
  echo "=== $tag 完了 $(date '+%F %T') ==="
  return 0
}

run s30v2  --data data_v2p;                        rc=$?; [ $rc -eq 0 ] || exit $rc
run s30v1b --data data_v4 --init-seed 20260917;   rc=$?; [ $rc -eq 0 ] || exit $rc

cmp_pair () {
  name="$1"; ca="$2"; cb="$3"; da="$4"; db="$5"
  if [ -f "$OUT/cmp_${name}.done" ]; then return 0; fi
  echo "=== 比較 $name $(date '+%T') ==="
  extra=""
  [ "$da" != "$db" ] && extra="--data-b $db"
  $PY -u compare_checkpoints.py --ckpt-a "$ca" --ckpt-b "$cb" --label-a "$name A" --label-b "$name B" \
      --data "$da" $extra --n 1000000 --no-verdict > "$OUT/cmp_${name}.log" 2>&1
  if [ $? -ne 0 ]; then echo "★ 比較 $name が落ちた"; tail -20 "$OUT/cmp_${name}.log"; return 1; fi
  date '+%F %T' > "$OUT/cmp_${name}.done"
}
cmp_pair AB  sl_baseline_frozen_s22spat.pth sl_baseline_frozen_s30v2.pth  data_v4/val_dataset.h5 data_v2p/val_dataset.h5 || exit 1
cmp_pair ApB sl_baseline_frozen_s30v1b.pth  sl_baseline_frozen_s30v2.pth  data_v4/val_dataset.h5 data_v2p/val_dataset.h5 || exit 1
cmp_pair AAp sl_baseline_frozen_s22spat.pth sl_baseline_frozen_s30v1b.pth data_v4/val_dataset.h5 data_v4/val_dataset.h5 || exit 1

$PY s30_analyze.py "$OUT/cmp_AB.log" "$OUT/cmp_ApB.log" "$OUT/cmp_AAp.log" | tee "$OUT/report.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "★ 判定台本が失敗"; exit 1; }
verdict=$(tail -1 "$OUT/report.txt" | sed -n 's/^VERDICT: \([A-Z]*\).*/\1/p')
case "$verdict" in
  ADOPT|REJECT|UNDECIDED) ;;
  *) echo "★ 判定が読めない: '$verdict'"; exit 1 ;;
esac
date '+%F %T' > "$OUT/done_verdict.txt"
echo "=== 第三十段 判定 $verdict $(date '+%F %T') ==="

if [ "$verdict" != "ADOPT" ]; then
  echo "    v5 は建てない (予め登録の規則)。使用者に報告する"
  exit 0
fi

echo "=== 判定 ADOPT -> data_v5 を特徴量 v2 で構築 $(date '+%F %T') ==="
bash stage29_build_v5.sh start v2
exit $?
