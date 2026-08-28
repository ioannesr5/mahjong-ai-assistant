#!/bin/bash
# 第六段: 立直/鳴きのつまみを粗く掃く。
#
# 【なぜ別のつまみに移るか】λ=20 は第三段で -0.0328 (p=0.057) を出したが
# 第四段で別の checkpoint では再現しなかった。第五段が決着をつけるが、
# どちらに転んでも「1 次元のつまみを対局評価で掃く」という道具立て自体は
# 有効なので、まだ触っていないつまみを試す価値がある。
#
# 【なぜ粗いのか】第二段〜第四段で分かったとおり、対応をつけても
# 1,600 半荘で拾えるのは 0.06 程度以上の差だけ。細かい掃きは無意味なので、
# まず ±2 という大きな値で「そもそも動くのか」だけを見る。
# 動けば細かく詰める。動かなければその方向は捨てる。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260831
N=1600
W=16

echo "=== 第五段の終了を待つ $(date +%H:%M:%S) ==="
while [ ! -f pool_dl20.csv ]; do sleep 180; done
sleep 20
echo "=== 第五段 終了を確認 $(date +%H:%M:%S) ==="

# ここで初めて rl_ppo_trainer.py につまみを足す。
# 評価が走っている間は触らない (spawn 時に読み直すので壊すと連鎖が飛ぶ)。
echo "=== つまみを適用 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe apply_knobs_patch.py || { echo "適用に失敗。中止。"; exit 1; }
if ! .venv/Scripts/python.exe -m py_compile rl_ppo_trainer.py; then
  echo "compile に失敗。git から戻して中止。"
  git checkout -- rl_ppo_trainer.py
  exit 1
fi
echo "適用と compile を確認"

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "knob_${name}.csv" "$@" > "s6_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s6_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

run "base"
run "riichi_p2" --riichi-bias 2.0
run "riichi_m2" --riichi-bias -2.0
run "call_p2"   --call-bias 2.0
run "call_m2"   --call-bias -2.0
echo "=== 第六段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe -u paired_test.py --prefix knob_
