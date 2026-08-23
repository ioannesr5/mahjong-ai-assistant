"""AWR の管線を通すための、小さな偽データセットを作る。

【なぜ要るか】
awr_trainer.py の学習ループと --diagnose は、まだ一度も実行されていない。
中の算術は tests/test_awr.py で確かめたが、
「Dataset を開いて -> 前向き -> 損失 -> 逆伝播 -> 保存」が通るかは別の話。
SL が 60 時間走り終わってから初めて動かして不具合に気づく、というのが
一番もったいない。data_v3/ には触れないので、代わりに同じ schema の
小さいものを作って端から端まで通す。

【何を似せて、何を似せないか】
似せる: schema (v4)、各フィールドの形と dtype、時系列キーの構造
      (1 局に複数手、1 局を 4 人で分け合う)
似せない: 牌の中身。ここで確かめたいのは管線であって麻雀ではない。
"""

from __future__ import annotations

import pathlib
import sys

import h5py
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import actions as A  # noqa: E402
from state_codec import (  # noqa: E402
    BIN_CHANNELS, CTX_CHANNELS, DEC_FIELDS, NUM_TILES,
)

SCHEMA_VERSION = 4


def make_fake_h5(path: str, n_games: int = 6, kyoku_per_game: int = 4,
                 steps_per_seat: int = 5, seed: int = 0,
                 waits_rate: float = 0.02) -> int:
    """時系列キーが筋の通った偽データを書き、件数を返す。

    1 局につき 4 人 x steps_per_seat 手。TD 残差はこの並びを辿るので、
    ここが雑だと管線を通しても意味が無い。
    """
    rng = np.random.default_rng(seed)
    game, kyoku, step, actor = [], [], [], []
    for g in range(n_games):
        for k in range(kyoku_per_game):
            for seat in range(4):
                for t in range(steps_per_seat):
                    game.append(g); kyoku.append(k); actor.append(seat); step.append(t)
    n = len(game)

    # 局ごとに収支を共有させる (本物と同じ性質)。ここが AWR の帰属問題の芯。
    kyoku_key = np.asarray(game) * 100 + np.asarray(kyoku)
    uniq = {k: rng.normal(0, 0.3) for k in np.unique(kyoku_key)}
    score = np.array([uniq[k] for k in kyoku_key], dtype=np.float32)
    final = np.repeat(rng.choice([1.2, 0.3, -0.1, -1.8], size=n_games), n // n_games
                      ).astype(np.float32)[:n]

    # 合法手は必ず 1 つ以上。target_action は必ず合法な位置から選ぶ。
    legal = np.zeros((n, A.N_ACTIONS), dtype=np.uint8)
    act = np.empty(n, dtype=np.int16)
    for i in range(n):
        k = int(rng.integers(2, 8))
        idx = rng.choice(34, size=k, replace=False)      # 打牌 0..33 の範囲
        legal[i, idx] = 1
        act[i] = int(rng.choice(idx))

    data = {
        "state_bin": rng.integers(0, 2, (n, BIN_CHANNELS, NUM_TILES), dtype=np.uint8),
        "state_ctx": rng.normal(0, 1, (n, CTX_CHANNELS)).astype(np.float32),
        "state_dec": rng.integers(0, 4, (n, DEC_FIELDS), dtype=np.int16),
        "cond_vec": rng.normal(0, 1, (n, 16)).astype(np.float32),
        "seq_hist": rng.integers(0, 34, (n, 72), dtype=np.int16),
        "target_action": act,
        "legal_mask": legal,
        "decision_type": np.zeros(n, dtype=np.int8),      # 全て打牌にしておく
        "target_score": score,
        "target_score_final": final,
        "target_tenpai": rng.integers(0, 2, (n, 3)).astype(np.float32),
        "target_danger": rng.random((n, 102)).astype(np.float32),
        # waits_rate を上げると「同じ局に刺さり有り無しが両方ある」局が増える。
        # 局内層別の検定はそういう局しか使えないので、その経路を通すのに要る。
        "target_waits": (rng.random((n, 102)) < waits_rate).astype(np.float32),
        "game_id": np.asarray(game, dtype=np.int32),
        "kyoku_id": np.asarray(kyoku, dtype=np.int16),
        "step_id": np.asarray(step, dtype=np.int16),
        "actor": np.asarray(actor, dtype=np.int8),
    }

    with h5py.File(path, "w") as f:
        for name, arr in data.items():
            f.create_dataset(name, data=arr)
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["feature_version"] = "fake-for-pipeline-test"
        f.attrs["builder_git_hash"] = "0" * 8
    return n


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "fake_dataset.h5"
    print(f"{make_fake_h5(out):,} 件を {out} に書きました")
