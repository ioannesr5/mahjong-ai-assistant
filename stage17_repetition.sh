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
# 270 GB の data_v5 を作らずに済み、費用は 2 x 8.8 時間 (本番は 2 x 152 時間)。
#
# 【--epochs を明示する理由 — 1 回目はここで失敗した 2026-08-31】
# --epochs 未指定だと supervised_trainer.py が h5 の全行数からエポック数を逆算する。
# その計算は --train-limit を見ていなかったので、池を 1057 万に絞っても
# n_train = 1 億 574 万のままで epochs = round(2.5億/1.057億) = 2 になり、
# 1 エポック 41,305 歩 x 2 = 82,610 歩 < --max-steps 97,656 で打ち切られた。
# 結果 A は 2,115 万サンプル、B は 2,500 万サンプルとなり、**予算が 18% 違った**。
# 「池の大きさ」と「予算」が混ざるので、この実験は成立しなくなる。
# 7.3% 進んだところで気付いて捨てた。
#
# 本体側の逆算も直したが、ここでは **それに依存しない**。--epochs 3 を明示すれば
# どちらの池でも steps_per_epoch x 3 > 97,656 なので、--max-steps だけが効く。
#   A: 41,305 x 3 = 123,915 -> min(123915, 97656) = 97,656
#   B: 247,833 x 3 = 743,499 -> min(743499, 97656) = 97,656
# LR スケジュールも sched_steps = min(..., max_steps) = 97,656 で両者同一になる。
#
# 【先頭を切って良い理由】data_builder は対局リストを rng.permutation で
# シャッフルしてから train/val/test に切る (data_builder.py 314-325 行)。
# だから train の先頭 N 行は対局の無作為抽出であって「2024 年前半」ではない。
#
# 【構成は base のまま】第十六段が選ぶ構成ではなく、現行と同じ base で回す。
# データの問いと設計の問いを同時に動かさないため。
#
# 【判定は学習中の val ではなく compare_checkpoints.py で】
# 学習中の val 精度は 30,000 件の非対推定で SE 約 0.0024。見たいのは 0.002 の桁。
# 同じ検証行に対する 2 つの答えを対にして McNemar で数えれば SE は 1/4 以下になる。
# 100 万件なら食い違い率が最悪の 23.5% でも SE 0.00056、差 0 のときの
# 99% 上限は 0.00144 で、しきい値 0.002 を下回る。
# つまり差が出なかった場合に「測れない」ではなく「その効果は無い」と言える。
#
# 【事前に決めた規則】打牌精度で B - A >= +0.002 かつ両側 p < 0.01 なら data_v5 を作る。
# そうでなく 99% 上限が 0.002 を下回るなら「その大きさの効果は無い」として v4 で進む。
#
# 【この設計の偏り (先に書いておく)】A の池 1057 万は 39M パラメータに対して
# 1 パラメータあたり 0.27 サンプルしかなく、本番の v4 (2.7) より 10 倍過適合寄り。
# つまりこの実験は **「池が大きいほうが良い」と出やすい側に偏っている**。
# 「差が無い」と出たらそれは強い結論だが、「B が良い」と出た場合は
# 縮小したことの副作用かもしれず、そのまま 6 年ぶんの効果とは読めない。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

POOL_A=10574227          # 10%  -> 25,000,000 / 10,574,227 = 2.36 周
POOL_B=63445361          # 60%  -> 25,000,000 / 63,445,361 = 0.39 周
STEPS=97656              # 2500 万サンプル / batch 256
COMMON="--data data_v4 --max-steps $STEPS --epochs 3 --val-interval 3000 --val-samples 30000 --patience 999"

echo "=== 第十七段 開始 $(date +%H:%M:%S) ==="
echo "    A の池 $POOL_A (10%) / B の池 $POOL_B (60%) / 各 $STEPS 歩"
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
      > "s17_${tag}.log" 2>&1 &
  pid=$!

  # 【予算が本当に $STEPS になっているかを、走らせながら確かめる】
  # 1 回目の失敗はここを見ていなかったせいで 53 分無駄にした。
  # ヘッダは開始直後に出るので、出るまで待って照合し、違ったら即止める。
  for i in $(seq 1 40); do
    if tr '\r' '\n' < "s17_${tag}.log" 2>/dev/null | grep -aq "総ステップ"; then break; fi
    sleep 15
  done
  got=$(tr '\r' '\n' < "s17_${tag}.log" | grep -a "総ステップ" | head -1)
  echo "    $got"
  # 【桁区切りに注意】python 側は f"{total_steps:,}" で "97,656" と書く。
  # 一方 printf "%'d" はこの環境の locale では区切りを付けず "97656" を返すので、
  # 文字列のまま比べると **常に不一致になって、正しい実行を殺してしまう**。
  # 数字だけ取り出してカンマを除き、数値として比べる。
  got_n=$(echo "$got" | sed -n 's/.*総ステップ = \([0-9,]*\).*/\1/p' | tr -d ',')
  if [ "$got_n" != "$STEPS" ]; then
    echo "★ 総ステップが $STEPS ではなく '$got_n' になっている。"
    echo "  予算が揃わないので中止する (2026-08-31 の 1 回目と同じ失敗)。"
    kill $pid 2>/dev/null
    return 1
  fi
  echo "    予算の確認 合格 ($got_n 歩)"

  wait $pid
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
