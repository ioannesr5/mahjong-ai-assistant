#!/bin/bash
# 第十四段: **花色置換で出力を対称化する** と順位はどう動くか。
#
# 【なぜ今これを測るのか】第二十九章 第 6 項 (等変を構造に組み込む) は工期 1 週間で、
# 収益は「増広が要らなくなって学習コスト -30%」だった。だがその論証は
# 「対称性を学ぶのに容量と標本を使っている」という前提に立つ一方、
# 同じ章が「容量は瓶頸ではない (欠適合の側)」とも書いていて噛み合っていない。
#
# そこで先に前提を測った (equivariance_probe.py / symmetrize_probe.py):
#   * 今のモデルは花色置換に対して top-1 が 95.6% しか一致しない
#     (恒等置換は 1.0000 なので、探針の実装は正しい)
#   * 6 通りを対称化すると val 8 万件で
#       打牌 0.7670 -> 0.7698 (+0.0028、McNemar z=4.33、p<0.0001)
#       立直 0.8579 -> 0.8648 (+0.0069、z=2.25)
#   * 第二十二章の換算では 打牌 +0.0028 ≒ 平均順位 -0.039
#     **確認済みのどの改善 (-0.017) よりも大きい**
#
# 【この段の位置づけ】対称化は **再学習せずに今すぐ使える**。
# 等変を構造に入れたときに得られるはずのものを、1 週間の工事の前に先取りして
# 対局で直接測る。ここで出なければ第 6 項の前提も崩れる。
# 逆に出れば、第 6 項を待たずに使える改善が 1 つ増える (推論 6 倍の代償つき)。
#
# 【設計】基準は既存の deg_base.csv (種 20261001、2,400 半荘、平均 2.4937)。
# 同じ牌山なので配対検定がそのまま効く。補正は第 0 席だけ、残り 3 席は素のまま。
# **筛选段なので p 値は結論に使わない。**
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
SEED=20261001
N=2400
W=16

echo "=== 第十四段 開始 $(date +%H:%M:%S) ==="

if ! [ -f deg_base.csv ]; then
  echo "★ 基準の deg_base.csv が無い。中止する。"; exit 1
fi

nohup $PY -u stall_watchdog.py --done sym_on.csv \
    --pattern rl_ppo_trainer --chain stage14 > watchdog_s14.log 2>&1 &
echo "=== 番犬を起動 (完了マーカー sym_on.csv) ==="

if [ -f sym_on.csv ] && [ "$(wc -l < sym_on.csv | tr -d ' ')" -eq "$((N+1))" ]; then
  echo "=== 完了済み。飛ばす ==="
else
  echo "=== 対称化あり 開始 $(date +%H:%M:%S) ==="
  SUIT_SYMMETRIZE=1 $PY -u rl_ppo_trainer.py \
      --eval-only sl_baseline_frozen.pth --eval-only-hanchan $N --eval-workers $W \
      --eval-seed $SEED --eval-dump sym_on.csv > s14_sym.log 2>&1
  echo "  $(tr '\r' '\n' < s14_sym.log | grep -a '結果:' | sed 's/.*結果: //')"
  if ! [ -f sym_on.csv ]; then
    echo "  ★ CSV を残さなかった:"
    tr '\r' '\n' < s14_sym.log | grep -a -E "RuntimeError|Error:" | head -3
  fi
fi

echo "=== 第十四段 終了 $(date +%H:%M:%S) ==="
cp deg_base.csv sym_base.csv 2>/dev/null
$PY paired_test.py --prefix sym_
