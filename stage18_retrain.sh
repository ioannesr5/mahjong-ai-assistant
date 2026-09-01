#!/bin/bash
# 第十八段: SL の再学習 (約 152 時間)。
#
# 【構成の根拠】第十六段と第十七段で決まったものだけを入れる。
#
#   採用 (第十六段が 25 万件の対検定で確かめた):
#     --dropout 0.05        欠適合の側なので下げる。第二十九章 第 5 項
#     --value-classes 4     価値を順位分布にする
#     --lambda-dealin 0.3   放銃点数の補助頭 (schema 5 の新ラベル)
#     --lambda-outcome 0.3  局結末の補助頭 (schema 5 の新ラベル)
#   この 4 つ (= 試走の spat) は base に対して
#     打牌 +0.0042 (z=6.91) / 応答 +0.0076 (z=10.88) / 立直 -0.0025 (p=0.46)
#
#   不採用:
#     --spatial-heads   打牌 +0.0058 を買うが立直 -0.0362 (z=-8.78) を売る。
#                       頻度で重み付ければ勝つが、それは第四十四章で停止した読み方。
#                       立直は杠杆が大きく、値段が測れない。否決ではなく先送り。
#     --decision-weights 証拠が弱いので入れない (試走にも入れていない)
#
# 【データ】data_v4 (2024 のみ, 1 億 574 万サンプル, schema 5)。
# 第十七段: 池を 6 倍にしても打牌 +0.0005 ± 0.0003 (z=1.74, p=0.081)、
# 99% 上限 0.0011 < しきい値 0.002。**その大きさの効果は無い**と言い切れる。
# しかも A の池は 1 パラメータあたり 0.27 サンプルで本番の v4 (2.7) より
# 10 倍過適合寄り、つまり「池が大きいほうが良い」と出やすい側に偏った設計。
# それでも出なかった。よって 2019-2023 は足さない。
# 副次的な利点として data_v3 と行単位で同一なので、新旧の比較が
# 「設計の変更」だけを分離する。
#
# 【batch 512 の根拠】v3 の本番は batch 512 だった。二つの独立な検算で確認:
#   * 流水线进展.md の実測エポック境界 206,527 = 105,742,269 // 512
#     (256 なら 413,055 になる。docs 本文の「batch=256 を前提」は誤り)
#   * sl_metrics_v3.json の step 411,000 x 512 = 2.10 億 = 1.99 周、epoch 2 と整合
#     (256 なら 1.00 周で epoch 2 と矛盾する)
# 検証済みの変更以外は v3 の処方をそのまま踏襲する。
#
# 【tag を必ず付ける】tag 無しだと成果物が sl_baseline_frozen.pth になり、
# **現行の本番モデルを上書きする**。--tag v4 で sl_baseline_frozen_v4.pth に分ける。
#
# 【再開】途中で落ちても同じコマンドで sl_train_state_v4.pth から続く。
# 定期保存は 10 分ごと (検証の間隔とは独立)。
# 止めたいときは `touch sl_stop.flag` か Ctrl+C。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
TAG=v4
WANT_EPOCH=206527
WANT_TOTAL=413054

echo "=== 第十八段 開始 $(date +%H:%M:%S) ==="
if ! $PY dataset_ready.py data_v4 > /dev/null 2>&1; then
  echo "★ data_v4 が完成していない。中止する。"; exit 1
fi
if [ -f "s18_done_${TAG}.txt" ]; then
  echo "=== 既に完了している。何もしない ==="; exit 0
fi

# 前回のログを残す。上書きすると v3 との逐次比較の記録が消えるうえ、
# 追記にするとヘッダ照合が前回のヘッダを拾ってしまう。だから退避する。
if [ -f "s18_${TAG}.log" ]; then
  mv "s18_${TAG}.log" "s18_${TAG}.log.$(date +%Y%m%d_%H%M%S)"
fi

$PY -u supervised_trainer.py \
    --data data_v4 --tag "$TAG" \
    --batch-size 512 --max-samples 250000000 \
    --val-interval 1000 --val-samples 60000 \
    --dropout 0.05 --value-classes 4 \
    --lambda-dealin 0.3 --lambda-outcome 0.3 \
    --ckpt-minutes 10 \
    > "s18_${TAG}.log" 2>&1 &
pid=$!

# 【ヘッダを読んで、意図した設定になっているかを確かめる】
# 152 時間を投じる前に必ず見る。2026-08-31 に予算の取り違えを 2 回やっており
# (--max-steps が LR に効かない / エポック逆算が --train-limit を見ない)、
# **どちらもヘッダに書いてあった**。読まなかったから 53 分と 36 時間ぶんを捨てた。
for i in $(seq 1 60); do
  if tr '\r' '\n' < "s18_${TAG}.log" 2>/dev/null | grep -aq "総ステップ"; then break; fi
  sleep 15
done

hdr=$(tr '\r' '\n' < "s18_${TAG}.log" | grep -a -v "it/s\]$")
echo "$hdr" | head -14

fail=0
check () {   # check <説明> <実際> <期待>
  if [ "$2" != "$3" ]; then
    echo "★ $1: '$2' (期待 '$3')"; fail=1
  else
    echo "    確認 $1 = $3"
  fi
}
# 桁区切りに注意: python は "413,054" と書く。数字だけ取ってカンマを除き数値で比べる。
got_ep=$(echo "$hdr" | sed -n 's/.*1 エポック = \([0-9,]*\) ステップ.*/\1/p' | tr -d ',' | head -1)
got_tot=$(echo "$hdr" | sed -n 's/.*総ステップ = \([0-9,]*\).*/\1/p' | tr -d ',' | head -1)
got_tr=$(echo "$hdr" | sed -n 's/.*データセット: train=\([0-9,]*\).*/\1/p' | tr -d ',' | head -1)
check "1 エポックの歩数" "$got_ep" "$WANT_EPOCH"
check "総ステップ"       "$got_tot" "$WANT_TOTAL"
check "train の行数"     "$got_tr" "105742269"

if ! echo "$hdr" | grep -aq "dropout=0.05"; then echo "★ dropout が 0.05 でない"; fail=1
else echo "    確認 dropout = 0.05"; fi
if ! echo "$hdr" | grep -aq "価値ヘッド=4 way"; then echo "★ 価値ヘッドが 4 way でない"; fail=1
else echo "    確認 価値ヘッド = 4 way"; fi
# 空間ヘッドは **入れない** ことの確認 (入っていたら立直を売ってしまう)
if echo "$hdr" | grep -aq "spatial"; then echo "★ 空間ヘッドが入っている"; fail=1; fi
# --train-limit の行が出ていないこと (池を絞ってはいけない)
if echo "$hdr" | grep -aq "行に制限"; then echo "★ train が制限されている"; fail=1; fi

if [ $fail -ne 0 ]; then
  echo "★ ヘッダが意図と違う。152 時間を捨てないためにここで止める。"
  kill $pid 2>/dev/null
  exit 1
fi
echo "    ヘッダの確認 すべて合格。このまま回す"

wait $pid
rc=$?
if [ $rc -ne 0 ]; then
  echo "★ 第十八段が終了コード $rc で落ちた $(date +%H:%M:%S)"
  tr '\r' '\n' < "s18_${TAG}.log" | grep -a -v "it/s\]$" | tail -20
  exit 1
fi
# 【終了コード 0 は「完了」を意味しない 2026-09-01】
# supervised_trainer.py は「予算を使い切った」「早期終了した」
# 「sl_stop.flag で一時停止した」のどれでも 0 を返す。
# rc だけで印を書いていたので、13.1% (step 54,050) で一時停止しただけの実行を
# 「=== 第十八段 完了 ===」と記録し、s18_done_v4.txt まで書いてしまった。
# そのままだと次回は「既に完了している」と言って再開せず、見張りも即座に終了する。
# ログの終わり方を見て、本当に終わったときだけ印を書く。
if ! $PY s18_finished.py "s18_${TAG}.log" "$WANT_TOTAL"; then
  echo "=== 第十八段 中断 $(date +%H:%M:%S) — 完了印は書かない ==="
  echo "    同じコマンドをもう一度実行すれば sl_train_state_${TAG}.pth から続く。"
  exit 0
fi
date +"%Y-%m-%d %H:%M:%S" > "s18_done_${TAG}.txt"
echo "=== 第十八段 完了 $(date +%H:%M:%S) ==="
tr '\r' '\n' < "s18_${TAG}.log" | grep -a "samples/s\]" | tail -3
