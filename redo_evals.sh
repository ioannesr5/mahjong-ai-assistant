#!/bin/bash
# 全ての対局評価をやり直す。牌山が固定されていた不具合の修正後。
# --eval-seed を揃えるので、どのモデルも同じ牌の列を戦う (対応のある比較)。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260828
run () {  # $1=表示名 $2=重み $3...=追加引数
  name="$1"; shift; ck="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only "$ck" \
      --eval-only-hanchan 600 --eval-seed $SEED "$@" > "redo_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "redo_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}
run "01_SL_baseline"  sl_baseline_frozen.pth
run "02_ck278k"       smart_mahjong_base_policy_v3.pth.step278000_val0.9959
run "03_ck220k"       smart_mahjong_base_policy_v3.pth.step220000_val1.0021
run "04_AWR_delta"    smart_mahjong_awr.pth.run2_delta_beta0.30
run "05_AWR_mc"       smart_mahjong_awr.pth.run1_mc_rank2.54
run "06_value_l50"    sl_baseline_frozen.pth --danger-lambda 50 --gate value
run "07_danger_l50"   sl_baseline_frozen.pth --danger-lambda 50
run "08_danger_l20"   sl_baseline_frozen.pth --danger-lambda 20
run "09_tenpai_l50"   sl_baseline_frozen.pth --danger-lambda 50 --gate tenpai
run "10_danger_l100"  sl_baseline_frozen.pth --danger-lambda 100
run "11_value_l100"   sl_baseline_frozen.pth --danger-lambda 100 --gate value
run "12_tenpai_l20"   sl_baseline_frozen.pth --danger-lambda 20 --gate tenpai
echo "=== 全部終了 $(date +%H:%M:%S) ==="
