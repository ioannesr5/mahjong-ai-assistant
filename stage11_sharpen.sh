#!/bin/bash
# 第十一段: danger を **尖らせて** から罰にする。再学習は要らない、推論だけの旋回。
#
# 【なぜ】第十段の結論。AUC が同じでも順位は 11 倍違った
#   劣化オラクル keep=0.8 : AUC 0.910 -> -0.1896
#   本物の danger 頭 (山) : AUC 0.9074 -> -0.0171
# 違いは分布の形で、オラクルは疎で確信があり、頭は弥漫していて確信が無い。
# 離線 (sharpen_probe.py) では、順序を保ったまま形だけ尖らせると
# 1 手あたりの危険度削減の効率が 8.9 -> 19.5 と 2.2 倍になった。
# それが順位に出るかを実測する。
#
# 【設計】k=8 に固定して λ を掃く。離線では top8 が最良だった。
# 山が見つかったら k も掃く。種は 20261001 で pred4 (-0.0171) と対応がつく。
# **筛选段なので p 値は結論に使わない。**
#
# 【事前の見込み】離線の効率比から、山は -0.03 前後になる可能性がある。
# そうなれば協議の門 |Δ|>=0.02 を越えるので確認段に進める。
# ただし第三十五章の教訓どおり、離線指標は山の比較にしか使えない。実測が要る。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16
K=8

nohup .venv/Scripts/python.exe -u stall_watchdog.py --done shp_lam8.csv \
    --pattern rl_ppo_trainer --chain stage11 > watchdog_s11.log 2>&1 &
echo "=== 番犬を起動 (完了マーカー shp_lam8.csv) ==="

run () {
  lam="$1"; name="$2"
  csv="shp_${name}.csv"
  if [ -f "$csv" ] && [ "$(wc -l < "$csv" | tr -d ' ')" -eq "$((N+1))" ]; then
    echo "=== $name は完了済み。飛ばす ==="; return
  fi
  echo "=== $name (k=$K, λ=$lam) 開始 $(date +%H:%M:%S) ==="
  DANGER_SHARPEN_K=$K .venv/Scripts/python.exe -u rl_ppo_trainer.py \
      --eval-only sl_baseline_frozen.pth --eval-only-hanchan $N --eval-workers $W \
      --eval-seed $SEED --danger-lambda $lam \
      --eval-dump "$csv" > "s11_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s11_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f "$csv" ]; then
    echo "  ★ $name は CSV を残さなかった:"
    tr '\r' '\n' < "s11_${name}.log" | grep -a -E "RuntimeError|Error:" | head -3
  fi
}

run 2 "lam2"
run 4 "lam4"
run 8 "lam8"

echo "=== 第十一段 終了 $(date +%H:%M:%S) ==="
cp orc_base.csv shp_base.csv 2>/dev/null
.venv/Scripts/python.exe paired_test.py --prefix shp_
