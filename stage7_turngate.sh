#!/bin/bash
# 第七段: 巡目の門を粗く掃く。
#
# 【比較の基準は 2 つある】
#   turn_base    lambda=0        「補正そのものが要るか」
#   turn_flat20  lambda=20 平坦  「門が平坦より良いか」  <- こちらが本題
# 門つきと平坦はどちらも lambda を含むので方策が近く、対応の相関が高くなる。
# 基線との比較より細かい差が見えるはず。
#
# 【半荘数】2,400。SE は基線比で約 0.020、門つき vs 平坦ならもっと小さい。
# これは選抜の段であって確定ではない。勝った設定は別の種 2 つで 6,400 ずつ
# 取り直して確かめる (lambda=20 でやったのと同じ手順)。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260901
N=2400
W=16

echo "=== 第六段の終了を待つ $(date +%H:%M:%S) ==="
while ! { [ -f s6_call_m2.log ] && tr '\r' '\n' < s6_call_m2.log | grep -aq '結果:'; }; do sleep 180; done
sleep 20
echo "=== 第六段 終了を確認 $(date +%H:%M:%S) ==="

echo "=== 巡目の門を適用 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe apply_turngate_patch.py || { echo "適用に失敗。中止。"; exit 1; }
if ! .venv/Scripts/python.exe -m py_compile rl_ppo_trainer.py; then
  echo "compile に失敗。git から戻して中止。"; git checkout -- rl_ppo_trainer.py; exit 1
fi
echo "適用と compile を確認"

run () {
  name="$1"; shift
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only sl_baseline_frozen.pth \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "turn_${name}.csv" "$@" > "s7_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s7_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

run "base"
run "flat20"  --danger-lambda 20
run "lin40"   --danger-lambda 40 --gate turn
run "hard50"  --danger-lambda 20 --gate turn_hard --gate-threshold 0.5
run "hard35"  --danger-lambda 20 --gate turn_hard --gate-threshold 0.35
echo "=== 第七段 終了 $(date +%H:%M:%S) ==="

echo; echo "### 基線 (lambda=0) 比 ###"
.venv/Scripts/python.exe -u paired_test.py --prefix turn_
echo; echo "### 平坦 lambda=20 比 — こちらが本題 ###"
.venv/Scripts/python.exe -u - <<'PY'
import sys, csv, math, glob, os
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
def load(p):
    with open(p, encoding="utf-8") as fh:
        return {int(r["seed"]): int(r["rank"]) for r in csv.DictReader(fh)}
ref = load("turn_flat20.csv")
print(f"基準 turn_flat20.csv  {len(ref)} 半荘  平均順位 {np.mean(list(ref.values())):.4f}\n")
print(f"{'変体':<10}{'平均順位':>9}{'対応差':>9}{'SD':>7}{'SE':>8}{'z':>7}{'両側p':>9}{'rho':>7}")
for path in sorted(glob.glob("turn_*.csv")):
    name = os.path.basename(path)[5:-4]
    if name == "flat20":
        continue
    v = load(path); k = sorted(set(ref) & set(v))
    x = np.array([ref[j] for j in k], float); y = np.array([v[j] for j in k], float)
    d = y - x; se = d.std(ddof=1)/math.sqrt(len(d)); z = d.mean()/se
    print(f"{name:<10}{y.mean():>9.4f}{d.mean():>+9.4f}{d.std(ddof=1):>7.3f}"
          f"{se:>8.4f}{z:>7.2f}{math.erfc(abs(z)/math.sqrt(2)):>9.4f}"
          f"{np.corrcoef(x,y)[0,1]:>7.3f}")
PY
