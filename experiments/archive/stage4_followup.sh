#!/bin/bash
# 第四段: 第三段が肯定的だった場合にだけ走る追加検証。
#
# 【なぜ条件つきか】第三段で否定されたら、この 3 本 (約 3.75 時間) は
# 全部無駄になる。肯定的だったときにだけ次の 2 つの問いに進む:
#   4a. 動作点の詰め — 新しい種で λ=10 も測る。第二段では 5/10/20 が
#       いずれも基線より良かったが、互いに強く相関しているので
#       独立な確認にはなっていない。
#   4b. 一般性 — 同じ補正を別の checkpoint (ck278k) に当てて効くか。
#       効けばこれは 411k 個体の癖ではなく、この学習法が作る方策に共通の
#       「放銃risk の過小評価」ということになる。効かなければ個体差。
#
# 種・半荘数・worker 数は第三段と完全に揃える (揃えないと突き合わせ不能)。
cd "C:/Users/57680/mahjong-ai-assistant"
SEED=20260829
N=3200
W=16

echo "=== 第三段の終了を待つ $(date +%H:%M:%S) ==="
while [ ! -f confirm_dl20.csv ]; do sleep 60; done
sleep 10

GO=$(.venv/Scripts/python.exe - <<'PY'
import csv
def load(p):
    with open(p, encoding="utf-8") as fh:
        return {int(r["seed"]): int(r["rank"]) for r in csv.DictReader(fh)}
b, v = load("confirm_base.csv"), load("confirm_dl20.csv")
k = sorted(set(b) & set(v))
d = [v[i] - b[i] for i in k]
m = sum(d) / len(d)
var = sum((x - m) ** 2 for x in d) / (len(d) - 1)
se = (var / len(d)) ** 0.5
z = m / se
print("GO" if z < -1.0 else "STOP", f"n={len(d)} diff={m:.4f} se={se:.4f} z={z:.2f}")
PY
)
echo "=== 第三段の判定: $GO  $(date +%H:%M:%S) ==="
case "$GO" in
  GO*) : ;;
  *) echo "第三段が肯定的でなかったので第四段は走らない。"; exit 0 ;;
esac

run () {
  name="$1"; ck="$2"; shift 2
  echo "=== $name 開始 $(date +%H:%M:%S) ==="
  .venv/Scripts/python.exe -u rl_ppo_trainer.py --eval-only "$ck" \
      --eval-only-hanchan $N --eval-workers $W --eval-seed $SEED \
      --eval-dump "confirm_${name}.csv" "$@" > "s4_${name}.log" 2>&1
  echo "  $name  $(tr '\r' '\n' < "s4_${name}.log" | grep -a '結果:' | sed 's/.*結果: //')"
}

CK278=smart_mahjong_base_policy_v3.pth.step278000_val0.9959
run "dl10"     sl_baseline_frozen.pth --danger-lambda 10
run "ck278"    "$CK278"
run "ck278dl20" "$CK278" --danger-lambda 20
echo "=== 第四段 終了 $(date +%H:%M:%S) ==="
.venv/Scripts/python.exe -u paired_test.py --prefix confirm_
