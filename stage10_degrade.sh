#!/bin/bash
# 第十段: オラクルを **狙った精度まで劣化させて**、
# 「danger 頭の AUC が上がると順位はどれだけ動くか」の傾きを測る。
#
# 【なぜこれが要るか】第三十五章の残した問い。今あるのは
#   AUC 0.907 (予測、順位への寄与ほぼ 0) と AUC 1.0 (真値、λ=4 で -0.2783)
# の両端だけ。SL の作り直しは 152 時間かかるので、間の傾きを知らずに着手できない。
#
# 【劣化のやり方】各聴牌者について確率 1-keep で待ちを同じ枚数の無関係な牌へ移す。
# 分布の形 (疎で振幅が大きい) が保たれるので真値と同じ土俵で強さだけ落とせる。
# ラベルだけで対応表を先に測ってある (degrade_calibration.py):
#   keep 0.8 -> AUC 0.910 / 0.9 -> 0.956 / 0.95 -> 0.978 / 1.0 -> 1.0
#
# 【内蔵の検算 — ここが肝】danger 頭の全体 34 次元 AUC は 0.9074。
# keep=0.8 (AUC 0.910) はそれとほぼ同じ精度である。
#   - keep=0.8 の順位が pred と同じくほぼ 0 なら
#     -> AUC が順位を決めている。曲線は本物の改善にも当てはまる。
#   - keep=0.8 が大きく改善するなら
#     -> 無作為な誤りと本物の頭の誤りは別物。AUC だけ上げても駄目で、
#        曲線は当てにならない。**この場合それ自体が重要な発見になる。**
# どちらに転んでも分かることがある設計にしてある。
#
# 【種】20261001。orc4 (keep=1.0, λ=4) と同じ牌山なので対応がつく。
# 筛选段の種なので p 値は結論に使わない — これは上界と傾きの測定である。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20261001
N=2400
W=16
LAM=4

echo "=== 第九段の終了を待つ $(date +%H:%M:%S) ==="
for i in $(seq 1 720); do
  [ -f orc_pred8.csv ] && break
  sleep 60
done
if ! [ -f orc_pred8.csv ]; then
  echo "★ 第九段が終わっていない。第十段は開始しない。"; exit 1
fi
echo "=== 第九段 終了を確認 $(date +%H:%M:%S) ==="

# 評価が全て止まったことを確かめてから触る (spawn が読み直すため)
sleep 30

echo "=== 劣化のパッチを適用 $(date +%H:%M:%S) ==="
if ! .venv/Scripts/python.exe apply_degrade_patch.py; then
  echo "★ パッチの適用に失敗。中止する。"; exit 1
fi
if ! .venv/Scripts/python.exe -m py_compile rl_ppo_trainer.py; then
  echo "★ compile に失敗。控えから戻して中止する。"
  cp rl_ppo_trainer.py.bak_degrade rl_ppo_trainer.py
  exit 1
fi
echo "適用と compile を確認"

# ---- 煙試験: 劣化が本当に効いているかを 48 半荘で見る (結論には使わない) ----
echo "=== 煙試験 keep=0.3 $(date +%H:%M:%S) ==="
ORACLE_DEGRADE_KEEP=0.3 .venv/Scripts/python.exe -u rl_ppo_trainer.py \
    --eval-only sl_baseline_frozen.pth --eval-only-hanchan 48 --eval-workers 4 \
    --eval-seed 12345 --oracle-danger-lambda $LAM > s10_smoke.log 2>&1
smoke=$(tr '\r' '\n' < s10_smoke.log | grep -a '結果:' | sed 's/.*結果: //')
echo "  keep=0.3  $smoke"
if [ -z "$smoke" ]; then
  echo "★ 煙試験が結果を出さなかった。中止する。"
  tr '\r' '\n' < s10_smoke.log | grep -a -E "RuntimeError|Error:" | head -3
  exit 1
fi

# 第十段のあいだも黙って止まったら気付けるようにする。
# 第九段の番犬は orc_pred8.csv を見て既に終了しているため、ここで別に立てる。
nohup .venv/Scripts/python.exe -u stall_watchdog.py --done deg_k95.csv \
    --pattern rl_ppo_trainer --chain stage10 > watchdog_s10.log 2>&1 &
echo "=== 番犬を起動 (完了マーカー deg_k95.csv) ==="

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
      --eval-dump "$csv" > "s10_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s10_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f "$csv" ]; then
    echo "  ★ $name は CSV を残さなかった:"
    tr '\r' '\n' < "s10_${name}.log" | grep -a -E "RuntimeError|Error:" | head -3
  fi
}

run 0.80 "k80"
run 0.90 "k90"
run 0.95 "k95"

echo "=== 第十段 終了 $(date +%H:%M:%S) ==="
cp orc_base.csv deg_base.csv 2>/dev/null
cp orc_orc4.csv deg_k100.csv 2>/dev/null
.venv/Scripts/python.exe paired_test.py --prefix deg_
