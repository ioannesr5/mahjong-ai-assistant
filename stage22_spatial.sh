#!/usr/bin/env bash
# 第二十二段 —— 空間ヘッドの中規模試走。
#
# 【問い】第十六段 (400 万サンプル) で立直が -0.0362 落ちた。
# それは **構造的** なのか、**小標本の見せかけ** なのか。
#
# 【なぜ中規模か】直接 152 時間を投じて対局まで測るのは、
# 一番高い道具で安い問いを訊くことになる。第十七段と同じ手
# (2 x 8.7 時間で 2 x 152 時間の問いに答える) を使う。
# 精度は対局評価より二桁鋭い (立直の対 McNemar は 100 万行で SE 約 0.0016)。
#
# 【batch は 256】第十八段の 512 ではなく第十六段と同じにする。
# 4M -> 25M の比較で **変わるのが標本数だけ** になるように。
#
# 【完了の印】sl_metrics_v3_${tag}.json は検証のたびに書かれるので
# **走行中にも存在する**。印にすると途中で落ちた実行を「済んだ」と
# 誤判定して飛ばす (CLAUDE.md 第五条)。python が終了コード 0 で
# 抜けた後にシェルが書く s22_done_${tag}.txt を印にする。

set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

STEPS=97656          # 2500 万サンプル / batch 256
COMMON="--data data_v4 --max-steps $STEPS --epochs 3 --val-interval 3000 --val-samples 30000 --patience 999"

echo "=== 第二十二段 開始 $(date '+%F %H:%M:%S') ==="
echo "    1 腕 = ${STEPS} ステップ (2500 万サンプル / batch 256)"

if ! $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
  echo "★ data_v4 が完成していない。中止する。"; exit 1
fi
for f in supervised_trainer.py compare_checkpoints.py; do
  if [ ! -f "$f" ]; then echo "★ $f が無い。中止"; exit 1; fi
done
echo "    前提 確認"

run () {
  tag="$1"; shift
  if [ -f "s22_done_${tag}.txt" ]; then
    echo "=== $tag は完了済み。飛ばす ==="; return 0
  fi
  echo "=== $tag 開始 $(date '+%H:%M:%S') ==="
  echo "    追加の旗: $*"
  $PY -u supervised_trainer.py --tag "$tag" $COMMON "$@" > "s22_${tag}.log" 2>&1
  rc=$?
  tr '\r' '\n' < "s22_${tag}.log" | grep -a "samples/s\]" | tail -1

  if [ $rc -ne 0 ]; then
    echo "★ $tag が終了コード $rc で落ちた。連鎖を止める。"
    tr '\r' '\n' < "s22_${tag}.log" | grep -a -v "it/s\]$" | tail -20
    return 1
  fi
  # 【予算を使い切ったか】終了コード 0 は打ち切り・早期終了・完走の
  # どれでも返る。総ステップが期待どおりだったかを本文で確かめる。
  got=$(tr '\r' '\n' < "s22_${tag}.log" | grep -a "総ステップ" | head -1 \
        | sed -n 's/.*総ステップ = \([0-9,]*\).*/\1/p' | tr -d ',')
  if [ "$got" != "$STEPS" ]; then
    echo "★ $tag の総ステップが $STEPS ではなく '$got'。予算が違う。中止"
    return 1
  fi
  if [ ! -f "sl_baseline_frozen_${tag}.pth" ]; then
    echo "★ $tag の重みが書かれていない。中止"; return 1
  fi
  date '+%F %H:%M:%S' > "s22_done_${tag}.txt"
  echo "=== $tag 完了 $(date '+%H:%M:%S') ==="
  return 0
}

# 唯一の違いは --spatial-heads。それ以外は完全に同じ。
run s22spat --dropout 0.05 --value-classes 4 \
            --lambda-dealin 0.3 --lambda-outcome 0.3                  || exit 1
run s22full --dropout 0.05 --value-classes 4 --spatial-heads \
            --lambda-dealin 0.3 --lambda-outcome 0.3                  || exit 1

echo ""
echo "=== 対の McNemar (100 万検証行) $(date '+%H:%M:%S') ==="
# A=spat を基準に B=full を比べる。出力の「B - A」が full - spat になる。
$PY compare_checkpoints.py \
    --ckpt-a sl_baseline_frozen_s22spat.pth \
    --ckpt-b sl_baseline_frozen_s22full.pth \
    --label-a spat --label-b full \
    --n 1000000 | tee s22_compare.txt
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "★ 対の比較が落ちた"; exit 1; fi

# 全部通ってから最後に印を書く
date '+%F %H:%M:%S' > s22_done.txt
echo "=== 第二十二段 終了 $(date '+%F %H:%M:%S') ==="
echo "    判定は s22_预登记.md 第四節に従う (既定は「投じない」)"
