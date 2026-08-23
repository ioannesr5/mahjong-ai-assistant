#!/bin/sh
# 合併実験の終了を待つ (最大 90 分)。
n=0
while [ "$(tr '\r' '\n' < _ppo_combo.log 2>/dev/null | grep -c 'Eval Result')" -lt 4 ]; do
  sleep 60
  n=$((n+1)); [ "$n" -gt 90 ] && { echo "TIMEOUT waiting for combo"; break; }
done
echo "COMBO_DONE"
# 学習プロセスが完全に落ちるまで待つ (評価 worker の後始末を含む)
n=0
while [ "$(tasklist 2>/dev/null | grep -c python)" -gt 20 ]; do
  sleep 30
  n=$((n+1)); [ "$n" -gt 20 ] && break
done
sleep 30

# --- 候補 3: advantage 正規化を running (反復間 EMA) にする ---
# 対照 _ppo_opplong (adv_norm=batch, epochs=4, 1x, opponent sl, kl 1.0, 100 iter): 2.6145
# 変えるのは --adv-norm の 1 点のみ。
#
# 根拠: 既定 batch は毎回そのバッチの std で割るので、真の信号がどれだけ弱くても
# 更新幅は一定になる。CRN 探針の実測では逐局回報の 8 割が牌運なので、
# 大半のバッチは「ほぼ雑音」なのに満幅で方策を動かしている。
# これは「kl がどこまで離れたかで順位が決まる」(5 点で単調) という観測とも整合する。
# running なら尺度は平均的に 1 のまま (学習率と交絡しない) だが、
# 信号の弱いバッチはそのぶん更新が小さくなる。
#
# --eval-workers 4: 評価 10 プロセス同時起動で 8.5GB を一気に確保し、
# VSCode が OOM で 2 回落ちた (code 0xE0000008)。並列度は対局内容に影響しない。
rm -f smart_mahjong_ppo_latest_phase1_iter*.pth smart_mahjong_ppo_TRUE_BEST_phase1.pth
MJ_FRESH_START=1 timeout 43200 .venv/Scripts/python.exe rl_ppo_trainer.py \
  --num-workers 30 --steps-per-worker 256 --max-iterations 100 \
  --kl-beta 1.0 --opponent sl --adv-norm running \
  --eval-interval 25 --eval-hanchan 600 --eval-workers 4 \
  > _ppo_advnorm.log 2>&1
echo "advnorm rc=$?"
tr '\r' '\n' < _ppo_advnorm.log | grep -E "Eval Result|True Best"
