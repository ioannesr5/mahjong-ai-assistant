#!/bin/bash
# 第十三段: **凍結 trunk の上で danger 頭だけを取り替え、precision@1 が上がるかを測る。**
#
# 【なぜこの段があるのか】第十二段 (第四十一章) で
#   順位 = -0.2779 x precision@1 + 0.0289
# が本物の頭 (precision 0.1692 / 順位 -0.0171) まで含めて成り立つと分かった。
# つまり **precision@1 を上げれば順位が買える**。値段も出ている:
#   0.169 -> 0.30 で順位 -0.037 (打牌精度 +0.0027 に相当)
#
# 分かっていないのは「**上げられるのか**」の方である。
# 第二十九章の改造 (逐牌の 1x1 conv 頭ほか) が本当に precision を 1.8 倍にするのかは
# 誰も測っていない。そして precision@1 は **対局を回さずに val の h5 だけで測れる**。
# だから 152 時間を投じる前に、ここで数時間で確かめる。
#
# 【この段が下す判断】
#   B/C/D のどれかが A を明確に上回る -> 頭の形に伸びしろがある。全体再学習に根拠が付く
#   E が A を上回る                   -> 効くのは損失の重み付け。ほぼ無料で、152 時間は要らない
#   W が O を上回る                   -> 修正に使う頭を waits に替えるだけ。完全に無料
#   D でも上がらない                  -> 天井は trunk の特徴の側。頭の作り替えでは届かない
#                                        152 時間で直すべきは別の場所か、そもそも投じない
#
# 【対照を必ず一緒に走らせる】A (同じ形の MLP を白紙から) が無いと、
# B の改善が「形のおかげ」なのか「300k で焼き直しただけ」なのか分からない。
# 第三十一章から 4 回続けた失敗 (手製の細工が学習済みの信号に負ける) の原因は
# いつも対照の不在だった。
#
# 【筛选段である】ここで出るのは離線の precision であって順位ではない。
# 入選した改造は必ず対局で確認する。第四十一章で釘を刺したとおり、
# precision@1 が順位と対応することを確かめたのは
# **加性修正 p - λ·d、λ=4** の範囲だけである。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe
mkdir -p cache

# 【完了マーカーに _idx.npy を使う理由 2026-08-30】
# open_memmap は最初に **満額のファイルを確保する**。途中で落ちても
# cache/tr_map.npy は 5.5 GB のまま残り、中身は途中までしか埋まっていない。
# _map.npy の有無で「済んだ」と判定すると、再開時に **残り 58% がゼロのまま**の
# 特徴で頭を学習してしまう。数字は出るが全部でたらめになる。
# 実際に 22:55 に連鎖が落ちたとき、この状態のファイルが残っていた
# (300,000 件のうち 41.7% しか埋まっていなかった)。
# _idx.npy は flush の後の最後の一行で書くので、**これがあることが完走の証拠**。
N_TRAIN=300000
N_VAL=12000          # precision_probe.py の既定と同じ。O が 0.1692 を再現するか検算するため

echo "=== 第十三段 開始 $(date +%H:%M:%S) ==="

nohup $PY -u stall_watchdog.py --done head_D.pth \
    --pattern "cache_trunk_features|head_probe" --chain stage13 \
    > watchdog_s13.log 2>&1 &
echo "=== 番犬を起動 (完了マーカー head_D.pth) ==="

# ---------------------------------------------------------------- 0. 煙試験
# 本番の前に 2,000 件だけで配管を通す。ここで trunk の写しの検算も走る。
if ! [ -f cache/smoke_idx.npy ]; then
  echo "=== 0. 煙試験 (2,000 件) $(date +%H:%M:%S) ==="
  $PY -u cache_trunk_features.py --data data_v3/val_dataset.h5 \
      --out cache/smoke --n 2000 --pick linspace > s13_smoke.log 2>&1
  if ! grep -q "完了" s13_smoke.log; then
    echo "★ 煙試験が失敗した。中止する:"; tail -20 s13_smoke.log; exit 1
  fi
  grep -a "検査\|完了" s13_smoke.log
fi

# ---------------------------------------------------------------- 1. val を保存
if ! [ -f cache/va_idx.npy ]; then
  echo "=== 1. val を保存 ($N_VAL 件, linspace) $(date +%H:%M:%S) ==="
  $PY -u cache_trunk_features.py --data data_v3/val_dataset.h5 \
      --out cache/va --n $N_VAL --pick linspace > s13_cache_va.log 2>&1
  grep -a "検査\|完了" s13_cache_va.log
fi
if ! [ -f cache/va_idx.npy ]; then
  echo "★ val の保存に失敗した。中止する:"; tail -20 s13_cache_va.log; exit 1
fi

# ---------------------------------------------------------------- 2. 配管の検算
# 今の aux_danger を保存した hidden に通して precision@1 = 0.1692 が出るか。
# 出なければ保存の仕方かモデルの読み込みが壊れている。**先へ進めない。**
echo "=== 2. 配管の検算: O が 0.1692 を再現するか $(date +%H:%M:%S) ==="
$PY -u head_probe.py --val-cache cache/va --train-cache cache/va \
    --variants O,W > s13_verify.log 2>&1
grep -a -E "^  O |^  W |precision@1" s13_verify.log

# ここでは報告側 (奇数番 6,000 件) の値が出るので 0.1692 とは標本が違う。
# ずれの許容は ±0.02 とする。それを超えたら配管を疑う。
OK=$($PY - <<'EOF'
import re, sys
try:
    t = open("s13_verify.log", encoding="utf-8", errors="replace").read()
except OSError:
    print("NG"); sys.exit()
m = re.search(r"^  O .*?([0-9]\.[0-9]{4})", t, re.M)
print("OK" if m and abs(float(m.group(1)) - 0.1692) < 0.02 else "NG")
EOF
)
if [ "$OK" != "OK" ]; then
  echo "★ O が 0.1692 を再現しない。配管を疑う。第十三段は中止する。"
  tail -30 s13_verify.log
  exit 1
fi
echo "配管の検算に合格"

# ---------------------------------------------------------------- 3. 訓練用を保存
if ! [ -f cache/tr_idx.npy ]; then
  echo "=== 3. 訓練用を保存 ($N_TRAIN 件, 無作為) $(date +%H:%M:%S) ==="
  $PY -u cache_trunk_features.py --data data_v3/train_dataset.h5 \
      --out cache/tr --n $N_TRAIN --pick random > s13_cache_tr.log 2>&1
  grep -a "検査\|完了" s13_cache_tr.log
fi
if ! [ -f cache/tr_idx.npy ]; then
  echo "★ 訓練用の保存に失敗した。中止する:"; tail -20 s13_cache_tr.log; exit 1
fi

# ---------------------------------------------------------------- 4. 本番
echo "=== 4. 頭の比較 (O,W,A,E,B,C,D) $(date +%H:%M:%S) ==="
$PY -u head_probe.py --train-cache cache/tr --val-cache cache/va \
    --variants O,W,A,E,B,C,D 2>&1 | tee s13_probe.log

echo "=== 第十三段 終了 $(date +%H:%M:%S) ==="
