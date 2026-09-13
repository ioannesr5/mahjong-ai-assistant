#!/usr/bin/env bash
# 第二十八段 —— 重複率の探針。予算を上げたとき data_v5 が要るかを決める。
#
# 【問い】§46 は 2.36 周 対 0.39 周で「重複は打牌 0.002 に値しない」と示した。
# 予算を上げると周数が増える。4.73 周 対 0.79 周で咬み始めるかを見る。
# (v4 の実訓練は 2.0 周。予算 2 倍の実際は 4.0 周なので、4.73 はそれより苛酷)
#
# 【配方は v4】次の再訓練が使う配方で問う。§46 (base 配方) の数とは引き算しない。
#
# 【epoch の罠 —— 必ず読むこと】§46 の 1 回目は A の歩数が epoch 数で切られて
# 予算が揃わず、53 分無駄にした。**今回 --epochs 3 のままだと同じことが起きる**:
#   A: 41,305 歩/epoch x 3 = 123,915 歩 (予算 195,312 の 63%)
# だから --epochs 6。走らせる前に算術で確かめ、走らせた後にヘッダでも確かめる。
#
# 【判定】compare_checkpoints.py の判定文は §46 の規則 (真ん中に死区) なので
# --no-verdict で切り、s28_analyze.py が区間としきい値の位置だけで判じる。
#
# 予め登録: s28_预登记.md

set -u
export PYTHONIOENCODING=utf-8
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

POOL_A=10574227          # 10%  -> 50,000,000 / 10,574,227 = 4.73 周
POOL_B=63445361          # 60%  -> 50,000,000 / 63,445,361 = 0.79 周
BATCH=256
STEPS=195312             # 5,000 万サンプル / batch 256
EPOCHS=6
RECIPE="--dropout 0.05 --value-classes 4 --lambda-dealin 0.3 --lambda-outcome 0.3"
COMMON="--data data_v4 --batch-size $BATCH --max-steps $STEPS --epochs $EPOCHS --val-interval 3000 --val-samples 30000 --patience 999 $RECIPE"

echo "=== 第二十八段 開始 $(date '+%F %T') ==="
echo "    A 池 $POOL_A / B 池 $POOL_B / 各 $STEPS 歩 (batch $BATCH, epochs $EPOCHS)"
echo "    配方 $RECIPE"

# ---- 閂 1: 走らせる前に epoch の算術 --------------------------------------
for P in "$POOL_A" "$POOL_B"; do
  SPE=$(( P / BATCH ))
  CAP=$(( SPE * EPOCHS ))
  if [ "$CAP" -lt "$STEPS" ]; then
    echo "★ 池 $P: ${SPE} 歩/epoch x ${EPOCHS} = ${CAP} < ${STEPS}。epoch で歩数が切られる。中止"
    exit 1
  fi
  echo "    池 $P: ${SPE} 歩/epoch x ${EPOCHS} = ${CAP} >= ${STEPS}  合格"
done

# ---- 閂 2, 3: データと池の縮小 ------------------------------------------------
if ! $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
  echo "★ data_v4 が完成していない。中止"; exit 1
fi
if ! $PY test_train_limit.py > s28_limit_check.log 2>&1; then
  echo "★ --train-limit の確認に失敗。中止"; tail -20 s28_limit_check.log; exit 1
fi
echo "    --train-limit の確認 合格"

run () {
  tag="$1"; limit="$2"
  if [ -f "s28_done_${tag}.txt" ]; then
    echo "=== $tag は完了済み。飛ばす ==="; return 0
  fi
  echo "=== $tag 開始 $(date '+%F %T')  池 $limit 行 ==="
  $PY -u supervised_trainer.py --tag "$tag" $COMMON --train-limit "$limit" \
      > "s28_${tag}.log" 2>&1 &
  pid=$!

  # ---- 閂 4: 走り出した後、ヘッダの総ステップを数値で照合 ----------------------
  for i in $(seq 1 40); do
    if tr '\r' '\n' < "s28_${tag}.log" 2>/dev/null | grep -aq "総ステップ"; then break; fi
    sleep 15
  done
  got=$(tr '\r' '\n' < "s28_${tag}.log" | grep -a "総ステップ" | head -1)
  echo "    $got"
  # 桁区切りに注意 (python は "195,312" と書く)。数字だけ抜いてカンマを除き数値で比べる
  got_n=$(echo "$got" | sed -n 's/.*総ステップ = \([0-9,]*\).*/\1/p' | tr -d ',')
  if [ "$got_n" != "$STEPS" ]; then
    echo "★ 総ステップが $STEPS ではなく '$got_n'。予算が揃わない。"
    echo "  学習器の目印ファイルで綺麗に止める (保存してから終了する)。"
    touch sl_stop.flag
    wait $pid
    echo "  ★ 間違った予算の再開状態 sl_train_state_${tag}.pth が残っている。"
    echo "    原因を直してから、それを手で消して再実行すること (自動では消さない)。"
    return 1
  fi
  echo "    予算の確認 合格 ($got_n 歩)"

  wait $pid
  rc=$?
  tr '\r' '\n' < "s28_${tag}.log" | grep -a "samples/s\]" | tail -1
  if [ $rc -ne 0 ]; then
    echo "★ $tag が終了コード $rc で落ちた。連鎖を止める。"
    tr '\r' '\n' < "s28_${tag}.log" | grep -a -v "it/s\]$" | tail -20
    return 1
  fi
  if [ ! -f "sl_baseline_frozen_${tag}.pth" ]; then
    echo "★ $tag の重みが書かれていない。中止"; return 1
  fi
  date '+%F %T' > "s28_done_${tag}.txt"
  echo "=== $tag 完了 $(date '+%F %T') ==="
  return 0
}

run s28_rep_small "$POOL_A" || exit 1
run s28_rep_big   "$POOL_B" || exit 1

echo ""
echo "=== 学習曲線 (過適合が起きたか。描述のみ) ==="
for t in s28_rep_small s28_rep_big; do
  echo "--- $t ---"
  tr '\r' '\n' < "s28_${t}.log" | grep -a "samples/s\]" | tail -8
done

echo ""
echo "=== 突き合わせ $(date '+%T') ==="
$PY -u compare_checkpoints.py \
    --ckpt-a sl_baseline_frozen_s28_rep_small.pth \
    --ckpt-b sl_baseline_frozen_s28_rep_big.pth \
    --label-a "小さい池 1057 万 x 4.73 周" \
    --label-b "大きい池 6345 万 x 0.79 周" \
    --data data_v4/val_dataset.h5 --n 1000000 --no-verdict \
    > s28_compare.log 2>&1
if [ $? -ne 0 ]; then echo "★ 比較が落ちた"; tail -20 s28_compare.log; exit 1; fi

$PY s28_analyze.py s28_compare.log | tee s28_report.txt
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "★ 判定台本が失敗"; exit 1; }

date '+%F %T' > s28_done.txt
echo "=== 第二十八段 終了 $(date '+%F %T') ==="
