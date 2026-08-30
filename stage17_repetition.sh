#!/bin/bash
# 第十七段: **年を足すべきか** を、年を足さずに測る。
#
# 【問い】再学習の予算は 2.5 億サンプルで固定されている。
#   data_v4 (2024 のみ, 1.057 億)      -> 2.36 周
#   data_v5 (2019-2024, 約 6.34 億)    -> 0.39 周
# 勾配ステップ数は **どちらも同じ**。変わるのは反復回数だけ。
# つまり問いは「2.36 周の反復は、0.39 周に比べて損をしているか」ただ一つ。
#
# 【仕掛け】反復回数は池を **大きく** しなくても、**小さく** すれば同じ比で作れる。
#   A: 予算 2500 万 / 池 1057 万 (v4 の 10%) = 2.36 周   <- v4 で再学習した場合と同じ比
#   B: 予算 2500 万 / 池 6345 万 (v4 の 60%) = 0.39 周   <- v5 で再学習した場合と同じ比
# 池の比 6 倍は 2024 の 1 年に対する 2019-2024 の 6 年と同じ。
# ステップ数・LR 曲線・検証セットはすべて同一で、違うのは反復回数だけ。
# 270 GB の data_v5 を作らずに済み、費用は 2 x 8.8 時間 = 17.5 時間 (本番は 2 x 152 時間)。
#
# 【先頭を切って良い理由】data_builder は対局リストを rng.permutation で
# シャッフルしてから train/val/test に切る (data_builder.py 314-325 行)。
# だから train の先頭 N 行は対局の無作為抽出であって「2024 年前半」ではない。
# test_train_limit.py で、上限を超える行を引かないことまで確認済み。
#
# 【構成は base のまま】第十六段が選ぶ構成ではなく、現行と同じ base で回す。
# データの問いと設計の問いを同時に動かさないため (第十六段を base/full/spat に
# 割ったのと同じ理由)。副作用として第十六段の結果を待たずに始められる。
#
# 【判定は学習中の val ではなく compare_checkpoints.py で】
# 学習中に出る val 精度は 30,000 件の非対推定で SE 約 0.0024。見たいのは 0.002 の桁。
# 同じ検証行に対する 2 つの答えを対にして McNemar で数えれば SE は 1/4 以下になる。
#
# 【事前に決めた規則】打牌精度で B - A >= +0.002 かつ両側 p < 0.01 なら data_v5 を作る。
# そうでなく 99% 上限が 0.002 を下回るなら「その大きさの効果は無い」として v4 で進む。
# 上限が 0.002 を超えるなら検出力不足なので件数を増やす。
#
# 【この設計の偏り (先に書いておく)】A の池 1057 万は 39M パラメータに対して
# 1 パラメータあたり 0.27 サンプルしかなく、本番の v4 (2.7) より 10 倍過適合寄り。
# つまりこの実験は **「池が大きいほうが良い」と出やすい側に偏っている**。
# だから「差が無い」と出たらそれは強い結論だが、「B が良い」と出た場合は
# 縮小したことの副作用かもしれず、そのまま 6 年ぶんの効果とは読めない。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

FULL=105742269
POOL_A=10574227          # 10%  -> 25,000,000 / 10,574,227 = 2.36 周
POOL_B=63445361          # 60%  -> 25,000,000 / 63,445,361 = 0.39 周
STEPS=97656              # 2500 万サンプル / batch 256
COMMON="--data data_v4 --max-steps $STEPS --val-interval 3000 --val-samples 30000 --patience 999"

echo "=== 第十七段 開始 $(date +%H:%M:%S) ==="
echo "    全 $FULL 行 / A の池 $POOL_A (10%) / B の池 $POOL_B (60%)"
if ! $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
  echo "★ data_v4 が完成していない。中止する。"; exit 1
fi

# 池が本当に縮んでいることを毎回確かめる。縮んでいなければ A と B は同じものになり、
# 「差が無い」という結論がそのまま誤りになる (この段の結論は差が無いこと側にある)。
if ! $PY test_train_limit.py > s17_limit_check.log 2>&1; then
  echo "★ --train-limit の確認に失敗した。中止する。"; tail -20 s17_limit_check.log; exit 1
fi
echo "    --train-limit の確認 合格"

run () {
  tag="$1"; limit="$2"
  if [ -f "s17_done_${tag}.txt" ]; then
    echo "=== $tag は完了済み。飛ばす ==="; return 0
  fi
  echo "=== $tag 開始 $(date +%H:%M:%S)  池 $limit 行 ==="
  $PY -u supervised_trainer.py --tag "$tag" $COMMON --train-limit "$limit" \
      > "s17_${tag}.log" 2>&1
  rc=$?
  tr '\r' '\n' < "s17_${tag}.log" | grep -a "samples/s\]" | tail -1
  if [ $rc -ne 0 ]; then
    echo "★ $tag が終了コード $rc で落ちた。連鎖を止める。"
    tr '\r' '\n' < "s17_${tag}.log" | grep -a -v "it/s\]$" | tail -20
    return 1
  fi
  date +"%Y-%m-%d %H:%M:%S" > "s17_done_${tag}.txt"
  echo "=== $tag 完了 $(date +%H:%M:%S) ==="
  return 0
}

run rep_small "$POOL_A" || exit 1
run rep_big   "$POOL_B" || exit 1

echo
echo "=== 各実行の学習曲線 (過適合が起きたかを見る) ==="
for t in rep_small rep_big; do
  echo "--- $t ---"
  tr '\r' '\n' < "s17_${t}.log" | grep -a "samples/s\]" | tail -12
done

echo
echo "=== 突き合わせ $(date +%H:%M:%S) ==="
$PY -u compare_checkpoints.py \
    --ckpt-a sl_baseline_frozen_rep_small.pth \
    --ckpt-b sl_baseline_frozen_rep_big.pth \
    --label-a "小さい池 1057 万 x 2.36 周" \
    --label-b "大きい池 6345 万 x 0.39 周" \
    --data data_v4/val_dataset.h5 --n 1000000 --effect 0.002 \
    2>&1 | tee s17_compare.log | grep -a -v "^  [0-9,]*/"

echo
echo "=== 第十七段 終了 $(date +%H:%M:%S) ==="
