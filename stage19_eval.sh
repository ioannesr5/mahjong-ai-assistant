#!/usr/bin/env bash
# 第十九段 —— v4 が v3 より「強い」かを対局で測る。
#
# 【なぜ要るか】第十八段で打牌一致率は +0.0119 (z=40.6) 伸びた。だが
# 第四十四章で「打牌 +0.001 = 順位 -0.014」の換算係数を停止している。
# 換算率は **どの決定が変わったか** に依存するので、一致率から順位は出せない。
# 対局で測るしかない。
#
# 【設計】同じ --eval-seed を両者に食わせて対応のある差を取る。
# 基線は「2.50」ではなく **v3 が 0 席に座った実測値**。0 席は座次が
# 固定なので、同一モデル同士でも 2.50 ちょうどにはならない
# (20 半荘の試走で 2.40 が出た)。
#
# 【3 回に分ける理由】一気に 15,012 半荘を回すと、途中で止めたときに
# 何も残らない。1 回ぶん (5,004 半荘 x 両者) が終わるたびに印を書き、
# そこまでの合算で検定できるようにする。
#
# 【種が衝突しないこと】種 = base + worker_id*1e6 + idx。
# worker は 12 本 (最大 11,000,000)、idx は 417 まで。base の間隔を
# 30,000,000 取ってあるので回をまたいで重ならない。
# 環境側は seed*1000003 % (2^31-1) に潰すが、1000003 とこの素数は
# 互いに素で種は素数未満なので単射 —— 別の種が同じ牌山になることは無い。
#
# 【CPU で走る】評価は torch.device("cpu")。GPU は空いたままなので
# 学習と違って利用者の画面作業を止めない。12 プロセスで約 10GB。

set -u

export PYTHONIOENCODING=utf-8

# 既定は本番の値。環境変数で上書きできるのは、この台本自身を
# 小さい規模で一度通して **闸が本当に働くこと** を確かめるため
# (CLAUDE.md 第三条: 検証は実行であって bash -n ではない)。
WORKERS=${WORKERS:-12}
PER=${PER:-417}         # 1 プロセスあたりの半荘数
N=$(( WORKERS * PER ))  # 既定 5004。割り切れる数にしないと種の集合がずれる
BASES=${BASES:-"20260907 50260907 80260907"}
PREFIX=${PREFIX:-eval}  # 試走時に本番の出力を汚さないため

V3=sl_baseline_frozen.pth
V4=sl_baseline_frozen_v4.pth

echo "[stage19] 開始 $(date '+%F %T')"
echo "[stage19] 1 回 = ${N} 半荘 x 両者 (${WORKERS} プロセス x ${PER})"
echo "[stage19] 回数 3 / 合計 $(( N * 3 )) 半荘 x 両者"

# --- 前提の確認。ここで落とせば 4 時間を無駄にしない -----------------------
for f in "$V3" "$V4" paired_rank_test.py rl_ppo_trainer.py; do
  if [ ! -f "$f" ]; then
    echo "[stage19] ★ $f が無い。中止"
    exit 1
  fi
done
echo "[stage19] 前提ファイル 4 点 確認"

# 1 回ぶんを走らせる。$1=出力CSV $2=重み $3=種
run_one() {
  local out="$1" ckpt="$2" base="$3"
  if [ -f "$out" ]; then
    local have
    have=$(wc -l < "$out")
    if [ "$have" -eq $(( N + 1 )) ]; then
      echo "[stage19] $out は既に $have 行 (= ${N} 半荘) そろっている。飛ばす"
      return 0
    fi
    echo "[stage19] $out は $have 行しかない (期待 $(( N + 1 )))。取り直す"
    rm -f "$out"
  fi

  echo "[stage19] --- $out ($ckpt / 種 $base) 開始 $(date '+%F %T')"
  python rl_ppo_trainer.py --eval-only "$ckpt" \
    --eval-only-hanchan "$N" --eval-workers "$WORKERS" \
    --eval-seed "$base" --eval-dump "$out"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "[stage19] ★ 評価が終了コード $rc で落ちた ($out)"
    return 1
  fi

  # 【存在は完了ではない】CSV は全 worker が返ってから書かれるが、
  # 行数まで見ないと「途中で減った」を見逃す。
  if [ ! -f "$out" ]; then
    echo "[stage19] ★ 終了コードは 0 だが $out が無い"
    return 1
  fi
  local got
  got=$(wc -l < "$out")
  if [ "$got" -ne $(( N + 1 )) ]; then
    echo "[stage19] ★ $out が $got 行。期待は $(( N + 1 )) 行 (見出し込み)"
    return 1
  fi
  echo "[stage19] $out 完了 $got 行 $(date '+%F %T')"
  return 0
}

POOL_B=""
POOL_V=""
K=0
for BASE in $BASES; do
  K=$(( K + 1 ))
  B="${PREFIX}_r${K}_v3.csv"
  V="${PREFIX}_r${K}_v4.csv"
  MARK="s19_${PREFIX}_done_r${K}.txt"

  if [ -f "$MARK" ]; then
    echo "[stage19] 第 ${K} 回は済み。飛ばす"
  else
    run_one "$B" "$V3" "$BASE"
    if [ $? -ne 0 ]; then echo "[stage19] ★ 第 ${K} 回 基線で中止"; exit 1; fi
    run_one "$V" "$V4" "$BASE"
    if [ $? -ne 0 ]; then echo "[stage19] ★ 第 ${K} 回 変体で中止"; exit 1; fi
    # 印は最後に書く。両方の CSV が行数まで通ってから。
    echo "round $K base $BASE n $N done $(date '+%F %T')" > "$MARK"
  fi

  if [ -z "$POOL_B" ]; then POOL_B="$B"; POOL_V="$V";
  else POOL_B="${POOL_B},${B}"; POOL_V="${POOL_V},${V}"; fi

  echo ""
  echo "[stage19] ===== 第 ${K} 回まで合算 ====="
  python paired_rank_test.py "$POOL_B" "$POOL_V" --label-base v3 --label-var v4
  if [ $? -ne 0 ]; then echo "[stage19] ★ 検定が落ちた"; exit 1; fi
  echo ""
done

python paired_rank_test.py "$POOL_B" "$POOL_V" --label-base v3 --label-var v4 > "s19_${PREFIX}_report.txt"
if [ $? -ne 0 ]; then echo "[stage19] ★ 最終の検定が落ちた"; exit 1; fi

# 全部通ってから、最後に印を書く。
echo "all rounds done $(date '+%F %T')" > "s19_${PREFIX}_done.txt"
echo "[stage19] 完了 $(date '+%F %T')  報告は s19_${PREFIX}_report.txt"
