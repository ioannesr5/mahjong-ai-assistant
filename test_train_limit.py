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

def test_train_limit():
    PATH = "data_v4/train_dataset.h5"
    LIMIT = 10_574_227

    with h5py.File(PATH, "r") as f:
        full = f["target_action"].shape[0]

    ds_full = MahjongSupervisedDataset(PATH, is_train=True, seed=0)
    ds_lim = MahjongSupervisedDataset(PATH, is_train=True, seed=0, limit=LIMIT)

    assert len(ds_full) == full, "limit なしで既に短い -> この検査は何も検出できない"
    assert len(ds_lim) == LIMIT, f"limit が効いていない: {len(ds_lim):,}"
    assert len(ds_lim) < len(ds_full), "制限後が制限前と同じ -> 実験が成立しない"

    sampler = ResumableRandomSampler(len(ds_lim), seed=20260818)
    drawn = []
    for i, idx in enumerate(sampler):
        drawn.append(int(idx))
        if i >= 200_000:
            break
    drawn = np.array(drawn)
    assert drawn.max() < LIMIT, f"上限を超えた行を引いた: {drawn.max():,} >= {LIMIT:,}"
    assert len(np.unique(drawn)) == len(drawn), "同じ行を二度引いた (1 周内では起きないはず)"

    s2 = ResumableRandomSampler(len(ds_full), seed=20260818)
    over = 0
    for i, idx in enumerate(s2):
        if int(idx) >= LIMIT:
            over += 1
        if i >= 200_000:
            break
    assert over > 100_000, "制限なしでも上限を超えない -> 検査 2 は自明に通っていただけ"

    s = ds_lim[LIMIT - 1]
    assert tuple(s["state_2d"].shape) == (256, 4, 9)


if __name__ == "__main__":
    test_train_limit()
    print("\n合格: --train-limit は池を本当に縮めている")
