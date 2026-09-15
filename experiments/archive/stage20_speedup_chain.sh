#!/usr/bin/env bash
# 第二十段 —— 評価の高速化を決めきるまでの連鎖。
#
#   1. slot 掃引の完了を待つ (別途走行中)
#   2. 過程を並べたときの合計処理能力を測る
#   3. 物差しとの突き合わせを本番規模でやる (両腕 x 両装置)
#
# 【なぜ連鎖にするか】利用者が席を外していても進むようにするため。
# 各段の完了印は最後に書き、行数や終了コードを見てから次へ進む。
#
# 【生死判定は三状態】proc_alive.py は 0=生存 / 1=不在 / 2=使い方の誤り。
# 「検査が壊れた」を「終わった」と読み違えると、走行中のものを
# 終わったことにして先へ進んでしまう (08-31 の誤った ★ 連鎖消失と同じ罠)。

set -u
export PYTHONIOENCODING=utf-8

LOG=stage20_chain.log
say () { echo "[chain] $*" | tee -a "$LOG"; }

say "開始 $(date '+%F %T')"

# --- 1. slot 掃引の完了を待つ ---------------------------------------------
if [ -f sweep_slots_done.txt ]; then
  say "slot 掃引は既に完了している"
else
  say "slot 掃引の完了を待つ"
  waited=0
  while true; do
    if [ -f sweep_slots_done.txt ]; then say "slot 掃引 完了"; break; fi
    python proc_alive.py sweep_batched_slots.sh
    rc=$?
    if [ "$rc" -eq 1 ]; then
      say "★ slot 掃引が消えたのに完了印が無い。異常終了とみなして中止"
      exit 1
    fi
    if [ "$rc" -ne 0 ]; then
      say "生死の検査自体が失敗 rc=$rc。破壊的な判断はせず待機を続ける"
    fi
    sleep 30
    waited=$(( waited + 30 ))
    if [ "$waited" -gt 5400 ]; then
      say "★ 90 分待っても終わらない。中止"
      exit 1
    fi
  done
fi

# --- 2. 過程を並べたときの合計 --------------------------------------------
if [ -f sweep_procs_done.txt ]; then
  say "過程掃引は既に完了している"
else
  say "--- 過程掃引 開始 $(date '+%T')"
  bash sweep_batched_procs.sh
  if [ $? -ne 0 ]; then say "★ 過程掃引が落ちた"; exit 1; fi
  if [ ! -f sweep_procs_done.txt ]; then
    say "★ 終了コードは 0 だが完了印が無い"; exit 1
  fi
  say "過程掃引 完了 $(date '+%T')"
fi

# --- 3. 物差しとの突き合わせ (本番規模) -----------------------------------
# 24 半荘では短い。240 半荘、両腕 (v3/v4)、両装置 (cpu/dml) で確かめる。
# v4 を入れるのは、本番の 0 席が v4 で **構成が違う経路** だから。
say "--- 突き合わせ 開始 $(date '+%T')"
python verify_batched_eval.py --hanchan 240 --devices cpu,dml 2>&1 | tee -a "$LOG"
vrc=${PIPESTATUS[0]}
if [ "$vrc" -ne 0 ]; then
  say "★ 突き合わせが通らなかった (終了コード $vrc)。"
  say "  batched_eval は速いが別の物差しになっている。採用しない。"
  exit 1
fi
if [ ! -f batched_eval_verified.txt ]; then
  say "★ 突き合わせは通ったのに印が無い"; exit 1
fi
say "突き合わせ 合格 $(date '+%T')"

# 全部通ってから最後に印を書く
echo "chain done $(date '+%F %T')" > stage20_done.txt
say "完了 $(date '+%F %T')"
