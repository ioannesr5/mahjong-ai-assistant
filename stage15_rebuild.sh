#!/bin/bash
# 第十五段: **新しいラベルで h5 を作り直す** (data_v4)。
#
# 【なぜ 2024 だけにするか】牌譜は 2019〜2024 の 1,098,586 局が揃っているが、
# ここで一気に 6 年ぶんを入れると
#   「新しい頭とラベルが効いたのか」と「データが増えたのが効いたのか」
# が **永久に分けられなくなる**。
# data_v4 は data_v3 と **同じ種 (20260818) で同じ 2024 の牌譜** を使うので、
# 分割も 1 局単位で完全に一致する。つまり再学習の差は
# 「頭とラベルの変更」だけに帰属できる。
# 年を足すのは data_v5 として別に作り、data_v4 と比べて価値を測る。
#
# 【新しく入るもの】
#   target_dealin_pt      放銃点数 (100 点単位の int16、役無しは 0) — 第 3 項
#   target_kyoku_outcome  局の結末 4 分類 — 第 5 項
#   actor_skill           打者の強さ指数 — 第 4 項 (**書くだけ。学習では使わない**)
#
# 【順番】強さ指数は全牌譜 (2019〜2024) から作る。どの年を h5 に入れるかとは
# 独立で、多いほど推定が安定するため。
set -u
cd "C:/Users/57680/mahjong-ai-assistant"
PY=.venv/Scripts/python.exe

echo "=== 第十五段 開始 $(date +%H:%M:%S) ==="

# ---------------------------------------------------------------- 0. 第十四段の終了を待つ
# 【pgrep を使わない理由 2026-08-31】この環境の git-bash に pgrep は無く、
# 127 (command not found) を返す。`|| 死んだとみなす` と書くと
# 「コマンドが無い」を「条件が偽」と取り違える。実際 22:55 にこれで
# 「連鎖が消えた」と誤報し、生きているキャッシュ処理を自分で止めてしまった。
# proc_alive.py は 0=生存 / 1=不在 / 2=使い方の誤り を返し分ける。
echo "=== 第十四段の終了を待つ ==="
for i in $(seq 1 480); do
  [ -f sym_on.csv ] && break
  $PY proc_alive.py stage14_symmetrize.sh
  rc=$?
  if [ $rc -eq 1 ]; then echo "★ 第十四段の連鎖が消えた"; break; fi
  if [ $rc -ne 0 ]; then echo "★ 生存確認そのものが失敗した (終了コード $rc)。待機を続ける"; fi
  sleep 60
done
if ! [ -f sym_on.csv ]; then
  echo "★ 第十四段が終わっていない。CPU を奪わないよう第十五段は開始しない。"; exit 1
fi
echo "=== 第十四段 終了を確認 $(date +%H:%M:%S) ==="
sleep 30

# ---------------------------------------------------------------- 1. 強さ指数
if ! [ -f player_skill_index.json ]; then
  echo "=== 1. 強さ指数を作る (全牌譜 1,098,586 局) $(date +%H:%M:%S) ==="
  $PY -u build_skill_index.py --out player_skill_index.json > s15_skill.log 2>&1
  tail -14 s15_skill.log
fi
if ! [ -f player_skill_index.json ]; then
  echo "★ 強さ指数の作成に失敗した。中止する:"; tail -20 s15_skill.log; exit 1
fi

# ---------------------------------------------------------------- 2. 煙試験
# 本番の前に 300 局だけで新しい列が正しく入るかを確かめる。
echo "=== 2. 煙試験 (300 局) $(date +%H:%M:%S) ==="
rm -rf data_v4_smoke
$PY -u data_builder.py --logs data/logs/2024_mjai --out data_v4_smoke \
    --max-files 300 --workers 8 --skill-index player_skill_index.json \
    > s15_smoke.log 2>&1
$PY - <<'EOF'
import h5py, numpy as np, sys
ok = True
with h5py.File("data_v4_smoke/train_dataset.h5", "r") as f:
    print("  schema", f.attrs.get("schema_version"), "/ 列", len(f.keys()))
    for name in ("target_dealin_pt", "target_kyoku_outcome", "actor_skill"):
        if name not in f:
            print(f"  ★ {name} が無い"); ok = False; continue
        d = f[name][:]
        print(f"  {name:22s} {str(d.dtype):8s} 形 {d.shape} "
              f"平均 {float(np.mean(d)):.4f} 最大 {float(np.max(d)):.2f}")
    dp = f["target_dealin_pt"][:]
    wt = f["target_waits"][:]
    # 点が付くのは必ず待ちのマスに限る
    bad = int(((dp > 0) & (wt <= 0)).sum())
    print(f"  待ちでないのに点が付いたマス: {bad} (0 であるべき)")
    ok = ok and bad == 0
    sk = f["actor_skill"][:]
    print(f"  actor_skill の非ゼロ率 {float((sk != 0).mean()):.1%}")
sys.exit(0 if ok else 1)
EOF
if [ $? -ne 0 ]; then echo "★ 煙試験に失敗。中止する。"; exit 1; fi
rm -rf data_v4_smoke
echo "煙試験に合格"

# ---------------------------------------------------------------- 3. 本番
echo "=== 3. data_v4 を構築 (2024 の全 184,425 局) $(date +%H:%M:%S) ==="
$PY -u data_builder.py --logs data/logs/2024_mjai --out data_v4 \
    --workers 14 --skill-index player_skill_index.json > s15_build.log 2>&1
echo "=== 第十五段 終了 $(date +%H:%M:%S) ==="
tail -20 s15_build.log
ls -la data_v4/ 2>/dev/null
