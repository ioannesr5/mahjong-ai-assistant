#!/bin/bash
# 第十二段: **現実的に届く精度の範囲** で、precision と順位の関係を測る。
#
# 【なぜ第十段だけでは足りないか】第十段は keep 0.8/0.9/0.95/1.0 を測った。
# precision に直すと 0.81〜1.00 で、本物の danger 頭の precision@1 = 0.169 は
# **その区間の外**にある。AUC で揃えて選んだ区間だったが、
# その AUC 自体が順位を決める量ではなかったので、区間の選び方ごと外していた。
# 4 点が描く曲線を本物の頭に外挿しても意味が無い。
#
# 【この段が答える問い】precision を 0.17 から 0.3〜0.4 に上げたら順位はどれだけ動くか。
# これは第二十九章の「152 時間かけて SL を作り直すか」の判断材料そのものである。
# precision 0.8 は「見ただけで相手の待ちが分かる」に近く、人間の上級者にも届かない。
# **現実に狙えるのは 0.3〜0.5 の範囲**なので、そこに点を置く。
#
# keep -> precision は precision_probe.py の式で
#   precision = keep + (1-keep) * (1.72/34)
#   0.20 -> 0.216 / 0.35 -> 0.363 / 0.50 -> 0.525
#
# 種 20261001、λ=4、2,400 半荘。第十段の 4 点と同じ牌山なので直接つながる。
# **筛选段なので p 値は結論に使わない。**
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16
LAM=4

echo "=== 第十一段の終了を待つ $(date +%H:%M:%S) ==="
for i in $(seq 1 600); do
  [ -f shp_lam8.csv ] && break
  sleep 60
done
if ! [ -f shp_lam8.csv ]; then
  echo "★ 第十一段が終わっていない。第十二段は開始しない。"; exit 1
fi
echo "=== 第十一段 終了を確認 $(date +%H:%M:%S) ==="
sleep 30

if ! grep -q "_ORACLE_KEEP" rl_ppo_trainer.py; then
  echo "★ 劣化のパッチが当たっていない。中止する。"; exit 1
fi
echo "劣化パッチの存在を確認"

nohup .venv/Scripts/python.exe -u stall_watchdog.py --done deg_k50.csv \
    --pattern rl_ppo_trainer --chain stage12 > watchdog_s12.log 2>&1 &
echo "=== 番犬を起動 (完了マーカー deg_k50.csv) ==="

run () {
  keep="$1"; name="$2"
  csv="deg_${name}.csv"
  if [ -f "$csv" ] && [ "$(wc -l < "$csv" | tr -d ' ')" -eq "$((N+1))" ]; then
    echo "=== $name は完了済み。飛ばす ==="; return
  fi
  echo "=== $name (keep=$keep) 開始 $(date +%H:%M:%S) ==="
  ORACLE_DEGRADE_KEEP=$keep .venv/Scripts/python.exe -u rl_ppo_trainer.py \
      --eval-only sl_baseline_frozen.pth --eval-only-hanchan $N --eval-workers $W \
      --eval-seed $SEED --oracle-danger-lambda $LAM \
      --eval-dump "$csv" > "s12_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s12_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f "$csv" ]; then
    echo "  ★ $name は CSV を残さなかった:"
    tr '\r' '\n' < "s12_${name}.log" | grep -a -E "RuntimeError|Error:" | head -3
  fi
}

run 0.20 "k20"
run 0.35 "k35"
run 0.50 "k50"

echo "=== 第十二段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe paired_test.py --prefix deg_
