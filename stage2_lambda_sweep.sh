#!/bin/bash
# 第二段: danger 補正の lambda を 20 の周りで細かく掃く + 半荘ごとの記録を取る。
#
# 【なぜ】redo で lambda=20 だけが基線 (2.5067) を上回った (2.46)。
# だが 600 半荘の SE は独立標本なら 0.046 で、差 0.047 と同程度。
# 集計値だけでは真偽が決まらないので、同じ種の半荘どうしを突き合わせる
# (対応のある検定) ために --eval-dump を使う。
#
# 【種を揃える条件】種は seed_base + worker_id*1e6 + idx で決まるので、
# worker 数と半荘数が redo と同一でなければ突き合わせられない。
# だから 600 半荘 / 10 worker / seed 20260828 を厳守する。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260828

# redo が終わるまで待つ (最後の 12 番の結果行が出るまで)
echo "=== 第一段の終了を待つ $(date +%H:%M:%S) ==="
while true; do
  if [ -f redo_12_tenpai_l20.log ] && tr '\r' '\n' < redo_12_tenpai_l20.log | grep -aq '結果:'; then break; fi
  sleep 60
done
echo "=== 第一段 終了を確認 $(date +%H:%M:%S) ==="

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan 600 --eval-workers 10 --eval-seed $SEED \
      --eval-dump "dump_${name}.csv" "$@" > "s2_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s2_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

run "base"       # 補正なし。redo_01 (2.5067) を再現するはず = 決定性の確認も兼ねる
run "dl05"  --danger-lambda 5
run "dl10"  --danger-lambda 10
run "dl20"  --danger-lambda 20
run "dl30"  --danger-lambda 30
echo "=== 第二段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe -u paired_test.py
