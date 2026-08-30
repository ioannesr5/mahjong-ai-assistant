#!/bin/bash
# 第十六段: **152 時間を投じる前に、短い試走で構成を比べる。**
#
# 【なぜ要るか】再学習で入れる変更は 6 つある:
#   dropout 0.05 / 価値 4 way / 決定種別の重み / 空間ヘッド / 放銃点数頭 / 局結末頭
# 束にして一度に投じると、結果が悪かったときに **どれのせいか分からない**。
# かといって 1 つずつ切り分けるのは 6 x 152 時間で不可能。
#
# そこで **同じサンプル予算での短い試走** で比べる。第十三段で確立したやり方
# (安い離線の物差しで選別し、高い本番に進む前に落とす) の学習版。
#
# 【構成】実測 457 サンプル/秒 として 400 万サンプル ≒ 2.4 時間/本。
#   base  : data_v4 で従来の設定 (対照。データだけ新しい)
#   full  : 全部入り (決定種別の重みは 1,1,1 のまま = 証拠が弱いので入れない)
#   spat  : full から空間ヘッドだけ外す
# base と full の差が「ラベルと頭の変更」、full と spat の差が「空間ヘッド」。
#
# 【読み方の注意】400 万サンプルは収束にはほど遠い。**同じ予算での相対比較**
# にしか使えない。初期の差が最終の差を予測する保証は無いので、
# ここで見るのは「明らかに壊れている構成を落とす」ことであって、
# 「どれが最良か」を決めることではない。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
N=4000000
COMMON="--data data_v4 --max-steps 999999999 --max-samples $N --val-interval 3000 --val-samples 30000"

echo "=== 第十六段 開始 $(date +%H:%M:%S) ==="
if ! [ -f data_v4/train_dataset.h5 ]; then
  echo "★ data_v4 がまだ無い。第十五段の終了を待つこと。"; exit 1
fi

run () {
  tag="$1"; shift
  if [ -f "sl_metrics_v3_${tag}.json" ]; then
    echo "=== $tag は完了済み。飛ばす ==="; return
  fi
  echo "=== $tag 開始 $(date +%H:%M:%S) ==="
  echo "    追加の旗: $*"
  $PY -u supervised_trainer.py --tag "$tag" $COMMON "$@" > "s16_${tag}.log" 2>&1
  tr '\r' '\n' < "s16_${tag}.log" | grep -a "samples/s\]" | tail -1
}

run base
run full --dropout 0.05 --value-classes 4 --spatial-heads \
         --lambda-dealin 0.3 --lambda-outcome 0.3
run spat --dropout 0.05 --value-classes 4 \
         --lambda-dealin 0.3 --lambda-outcome 0.3

echo
echo "=== 第十六段 終了 $(date +%H:%M:%S) ==="
$PY - <<'EOF'
import json, os
rows = []
for tag in ("base", "full", "spat"):
    p = f"sl_metrics_v3_{tag}.json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            rows.append((tag, json.load(fh)))
if not rows:
    raise SystemExit("結果が無い")
print(f"  {'構成':6s} {'step':>8s} {'val_loss':>9s} {'打牌':>8s} {'応答':>8s} {'立直':>8s} {'top3':>8s}")
for tag, m in rows:
    print(f"  {tag:6s} {m.get('step',0):8,} {m.get('val_loss',0):9.4f} "
          f"{m.get('acc_discard',0):8.4f} {m.get('acc_response',0):8.4f} "
          f"{m.get('acc_riichi',0):8.4f} {m.get('top3',0):8.4f}")
d = {t: m for t, m in rows}
if "base" in d and "full" in d:
    g = d["full"]["acc_discard"] - d["base"]["acc_discard"]
    print(f"\n  full - base = {g:+.4f} (打牌精度)  第二十二章の換算で順位 {g/0.001*-0.014:+.4f}")
if "full" in d and "spat" in d:
    g = d["full"]["acc_discard"] - d["spat"]["acc_discard"]
    print(f"  full - spat = {g:+.4f}  (空間ヘッドの寄与だけ)")
print("\n  注意: 400 万サンプルは収束前。同じ予算での相対比較にのみ使う。")
print("  ここで見るのは『明らかに壊れた構成を落とす』ことであって、最良を決めることではない。")
EOF
