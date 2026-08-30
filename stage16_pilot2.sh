#!/bin/bash
# 第十六段 (やり直し): 152 時間を投じる前に、短い試走で構成を比べる。
#
# 【なぜ 1 回目をやり直すか】stage16_pilot.sh は 2 つの理由で壊れていた。
#
#  1) --max-samples 400 万 はエポック数の逆算にしか使われない。
#     data_v4 の 1 エポックは 1 億 574 万サンプルなので
#     round(4e6 / 105_742_269) = 0 -> max(1, 0) = 1 エポック = **全件**。
#     --max-steps に 999999999 を渡していたので打ち切りも効かず、
#     実測 36 時間コースだった (2.4 時間の予定に対して 15 倍)。
#     supervised_trainer.py の 793 行目のコメントが、まさにこの罠を警告している。
#
#  2) 学習率スケジュールもエポック全体で決まっていた。
#     413,055 ステップ / val_interval 3,000 -> cycles 137 -> warmup 6 サイクル
#     = 18,000 ステップ。予定していた 15,625 ステップの試走は **全区間が warmup 内**。
#     学習率は --lr 1e-4 に一度も到達しない (実測 step 9,000 で 5.05e-05)。
#     supervised_trainer.py 側は直した (test_sched_budget.py で確認)。
#
# 【学習率をどうするか】--no-warmup で 1e-4 固定にする。
# 直した後でも cycles=10 なので warmup は 1 サイクル = 1,500 ステップ、
# つまり最初の 10% を 1e-6 (ほぼ学習しない) で捨ててから 1e-4 に飛ぶ、という形になる。
# 試走の目的は **同じ予算での 3 構成の相対比較** であって最終性能ではないから、
# 3 本に完全に同じ、かつエポック長に依存しない定数 LR の方が物差しとして素直。
# 本番の 152 時間は従来どおり warmup + cosine で回す。
#
# 【完了の判定】sl_metrics_v3_${tag}.json は検証のたびに書かれるので
# **走行中にも存在する**。これを完了の印にすると、途中で落ちた実行を
# 「済んだ」と誤判定して飛ばす (CLAUDE.md 第五条)。
# python が終了コード 0 で抜けた後にシェルが書く s16_done_${tag}.txt を印にする。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
STEPS=15625          # 400 万サンプル / batch 256
COMMON="--data data_v4 --max-steps $STEPS --no-warmup --val-interval 1500 --val-samples 30000"

echo "=== 第十六段 (やり直し) 開始 $(date +%H:%M:%S) ==="
if ! $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
  echo "★ data_v4 が完成していない。中止する。"; exit 1
fi

run () {
  tag="$1"; shift
  if [ -f "s16_done_${tag}.txt" ]; then
    echo "=== $tag は完了済み。飛ばす ==="; return 0
  fi
  echo "=== $tag 開始 $(date +%H:%M:%S) ==="
  echo "    追加の旗: $*"
  $PY -u supervised_trainer.py --tag "$tag" $COMMON "$@" > "s16_${tag}.log" 2>&1
  rc=$?
  tr '\r' '\n' < "s16_${tag}.log" | grep -a "samples/s\]" | tail -1
  if [ $rc -ne 0 ]; then
    echo "★ $tag が終了コード $rc で落ちた。連鎖を止める。"
    tr '\r' '\n' < "s16_${tag}.log" | grep -a -v "it/s\]$" | tail -20
    return 1
  fi
  date +"%Y-%m-%d %H:%M:%S" > "s16_done_${tag}.txt"
  echo "=== $tag 完了 $(date +%H:%M:%S) ==="
  return 0
}

run base                                                        || exit 1
run full --dropout 0.05 --value-classes 4 --spatial-heads \
         --lambda-dealin 0.3 --lambda-outcome 0.3               || exit 1
run spat --dropout 0.05 --value-classes 4 \
         --lambda-dealin 0.3 --lambda-outcome 0.3               || exit 1

echo
echo "=== 第十六段 終了 $(date +%H:%M:%S) ==="
$PY summarize_stage16.py
