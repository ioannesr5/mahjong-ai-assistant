#!/usr/bin/env bash
# batched_eval.py の slot 数を振って処理能力の頂点を探す。
#
# 【なぜ要るか】前向きだけを測った bench_eval_forward.py では
# DirectML の batch=32 が 5,724 局面/秒で頂点、64 と 128 はそれより遅かった
# (3,244 / 4,254)。ただしあれは合成入力で、実際の評価には
# 局ごとの分岐 (席 0 の群と席 1-3 の群に分かれる) がある。
# 1 tick に流れる実際の batch は slot 数そのものではなく、その内訳になる。
# だから **実物で測り直す**。
#
# 【種について】slot 数を変えると種の集合が変わる
# (種 = base + slot_id*1e6 + idx)。ここは処理能力を測るだけなので
# 物差しとの突き合わせはしない。突き合わせは verify_batched_eval.py が
# slots=12 で行う (第十九段 第 1 回と同じ種になる)。
#
# 【この台本は物差しを変えない】現行の rl_ppo_trainer.py の評価経路には
# 一切触れない。batched_eval.py は別ファイルで、採用は突き合わせが
# 通ってから別途決める。

set -u
export PYTHONIOENCODING=utf-8

CKPT=${CKPT:-sl_baseline_frozen.pth}
SLOTS=${SLOTS:-"12 24 32 48 64 96 128"}
PER=${PER:-10}                 # 1 slot あたりの半荘数。slot 数によらず一定にする
SEED=${SEED:-77770000}
LOG=${LOG:-sweep_slots.log}

echo "[sweep] 開始 $(date '+%F %T')" | tee "$LOG"
echo "[sweep] 重み $CKPT / 1 slot あたり $PER 半荘" | tee -a "$LOG"

if [ ! -f "$CKPT" ]; then
  echo "[sweep] ★ $CKPT が無い。中止" | tee -a "$LOG"
  exit 1
fi

for S in $SLOTS; do
  N=$(( S * PER ))
  echo "" | tee -a "$LOG"
  echo "--- slots=$S  hanchan=$N  $(date '+%T') ---" | tee -a "$LOG"
  out=$(python batched_eval.py --ckpt-a "$CKPT" \
          --hanchan "$N" --slots "$S" --eval-seed "$SEED" --device dml 2>&1)
  rc=$?
  if [ "$rc" -ne 0 ]; then
    # 落ちた slot 数も情報なので、止めずに記録して次へ
    echo "  × 終了コード $rc" | tee -a "$LOG"
    echo "$out" | tail -5 | tee -a "$LOG"
    continue
  fi
  echo "$out" | grep -E "半荘/秒" | tee -a "$LOG"
done

echo "" | tee -a "$LOG"
echo "[sweep] 完了 $(date '+%F %T')" | tee -a "$LOG"
# 印は最後に書く
echo "done $(date '+%F %T')" > sweep_slots_done.txt
