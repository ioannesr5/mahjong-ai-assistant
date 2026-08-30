"""--train-limit が本当に効いているかを確かめる。

【なぜ要るか】第十七段は「同じサンプル予算のまま、池の大きさだけを変える」実験なので、
池が本当に小さくなっていなければ **A と B が同じものになり、差が出ないのは当たり前** になる。
そして差が出ないことが結論になる設計なので、この確認を飛ばすと
「効果なし」という誤った結論をそのまま採用してしまう。

grep でも import でも足りない。実際にサンプラを回して
**引かれた行番号が上限を超えていないこと** まで見る。
"""

from __future__ import annotations

import h5py
import numpy as np

from supervised_trainer import MahjongSupervisedDataset, ResumableRandomSampler

PATH = "data_v4/train_dataset.h5"
LIMIT = 10_574_227

with h5py.File(PATH, "r") as f:
    full = f["target_action"].shape[0]
print(f"h5 の全行数           {full:,}")

ds_full = MahjongSupervisedDataset(PATH, is_train=True, seed=0)
ds_lim = MahjongSupervisedDataset(PATH, is_train=True, seed=0, limit=LIMIT)
print(f"limit なし len()      {len(ds_full):,}")
print(f"limit={LIMIT:,} len() {len(ds_lim):,}")

# 1. この検査に検出力があるか (制限前と後が本当に違うか)
assert len(ds_full) == full, "limit なしで既に短い -> この検査は何も検出できない"
assert len(ds_lim) == LIMIT, f"limit が効いていない: {len(ds_lim):,}"
assert len(ds_lim) < len(ds_full), "制限後が制限前と同じ -> 実験が成立しない"

# 2. サンプラが上限を超えた行を引かないこと (len() だけ見ても分からない)
sampler = ResumableRandomSampler(len(ds_lim), seed=20260818)
drawn = []
for i, idx in enumerate(sampler):
    drawn.append(int(idx))
    if i >= 200_000:
        break
drawn = np.array(drawn)
print(f"\n抽出 {len(drawn):,} 行  最小 {drawn.min():,}  最大 {drawn.max():,}")
assert drawn.max() < LIMIT, f"上限を超えた行を引いた: {drawn.max():,} >= {LIMIT:,}"
assert len(np.unique(drawn)) == len(drawn), "同じ行を二度引いた (1 周内では起きないはず)"

# 3. 制限なしのサンプラなら上限を超える行を引くこと (= 検査が本物である証拠)
s2 = ResumableRandomSampler(len(ds_full), seed=20260818)
over = 0
for i, idx in enumerate(s2):
    if int(idx) >= LIMIT:
        over += 1
    if i >= 200_000:
        break
print(f"制限なしで上限超えを引いた回数 {over:,} / 200,001 "
      f"(期待 {(1 - LIMIT/full):.1%} ≒ {int(200001*(1-LIMIT/full)):,})")
assert over > 100_000, "制限なしでも上限を超えない -> 検査 2 は自明に通っていただけ"

# 4. 実際に 1 行読めること (length を縮めただけで読み出しが壊れていないか)
s = ds_lim[LIMIT - 1]
print(f"\n最終行 {LIMIT-1:,} の読み出し OK: state_2d {tuple(s['state_2d'].shape)} "
      f"target_action {int(s['target_action'])}")

print("\n合格: --train-limit は池を本当に縮めている")
