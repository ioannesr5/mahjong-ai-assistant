"""終局順位予測器 (GRP) と、それを使った報酬の回帰テスト"""

import numpy as np
import pytest
import torch

from placement_model import (
    FEATURE_DIM,
    GlobalRewardPredictor,
    build_features,
    extract_from_replay,
    final_rank,
)
from reward import RewardConfig, grp_hand_reward


def test_feature_dim_matches():
    f = build_features([25000] * 4, 0, 0, 1, 0, 0, 0)
    assert f.shape == (FEATURE_DIM,)
    assert np.isfinite(f).all()


def test_features_are_seat_relative():
    """同じ卓を別の席から見たら、自分の持ち点は必ず先頭に来ること"""
    scores = [30000, 20000, 25000, 25000]
    for seat in range(4):
        f = build_features(scores, seat, 0, 1, 0, 0, 0)
        assert f[0] == pytest.approx((scores[seat] - 25000) / 25000)
        assert f[4] == pytest.approx(0.0)  # 自分との点差は 0


def test_final_rank_breaks_ties_by_seat():
    assert [final_rank([25000] * 4, s) for s in range(4)] == [0, 1, 2, 3]
    assert final_rank([40000, 20000, 20000, 20000], 0) == 0
    assert final_rank([10000, 40000, 30000, 20000], 0) == 3


def test_model_outputs_a_probability_distribution():
    model = GlobalRewardPredictor()
    x = torch.from_numpy(np.stack([build_features([25000] * 4, s, 0, 1, 0, 0, 0) for s in range(4)]))
    probs = torch.softmax(model(x), dim=-1)
    assert probs.shape == (4, 4)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)


class _ConstantEvaluator:
    """テスト用: 持ち点の線形関数を期待順位点として返す"""

    def expected_placement(self, scores, seat, bakaze, kyoku, honba, kyotaku, oya):
        return (scores[seat] - 25000) / 25000.0


def test_grp_reward_is_the_change_in_expected_placement():
    config = RewardConfig()
    info = {
        "kyoku_before": {"scores": [25000] * 4, "bakaze": 0, "kyoku": 1,
                         "honba": 0, "kyotaku": 0, "oya": 0},
        "kyoku_after": {"scores": [33000, 17000, 25000, 25000], "bakaze": 0, "kyoku": 2,
                        "honba": 0, "kyotaku": 0, "oya": 1},
    }
    reward = grp_hand_reward(_ConstantEvaluator(), config, info, seat=0)
    assert reward == pytest.approx(8000 / 25000.0)


def test_grp_reward_uses_actual_placement_at_the_end_of_the_hanchan():
    """最終局では期待値ではなく実際の順位点を使う (telescope の終端)"""
    config = RewardConfig()
    info = {
        "kyoku_before": {"scores": [25000] * 4, "bakaze": 1, "kyoku": 4,
                         "honba": 0, "kyotaku": 0, "oya": 3},
        "kyoku_after": None,
        "final_scores": [40000, 20000, 20000, 20000],
    }
    reward = grp_hand_reward(_ConstantEvaluator(), config, info, seat=0)
    assert reward == pytest.approx(config.rank_bonus[0] - 0.0)


def test_grp_rewards_telescope_to_the_final_placement():
    """
    全局の報酬の総和が「実際の順位点 - 開始局面の期待値」に一致すること。
    これが成り立つから、密な報酬を足しても最適化しているのは順位そのものになる。
    """
    config = RewardConfig()
    evaluator = _ConstantEvaluator()
    trajectory = [
        ([25000] * 4, [30000, 20000, 25000, 25000]),
        ([30000, 20000, 25000, 25000], [28000, 22000, 25000, 25000]),
        ([28000, 22000, 25000, 25000], [35000, 15000, 25000, 25000]),
    ]
    total = 0.0
    for i, (before, after) in enumerate(trajectory):
        last = i == len(trajectory) - 1
        info = {
            "kyoku_before": {"scores": before, "bakaze": 0, "kyoku": i + 1,
                             "honba": 0, "kyotaku": 0, "oya": i % 4},
            "kyoku_after": None if last else {"scores": after, "bakaze": 0, "kyoku": i + 2,
                                              "honba": 0, "kyotaku": 0, "oya": (i + 1) % 4},
            "final_scores": after if last else None,
        }
        total += grp_hand_reward(evaluator, config, info, seat=0)

    start_ev = evaluator.expected_placement([25000] * 4, 0, 0, 1, 0, 0, 0)
    final_uma = config.rank_bonus[final_rank(trajectory[-1][1], 0)]
    assert total == pytest.approx(final_uma - start_ev)


@pytest.mark.skipif(
    not __import__("glob").glob("data/logs/**/*.mjson", recursive=True),
    reason="牌譜が無い環境ではスキップ",
)
def test_extract_from_replay_labels_are_consistent():
    import glob as _glob

    path = sorted(_glob.glob("data/logs/**/*.mjson", recursive=True))[0]
    features, labels = extract_from_replay(path)
    assert len(features) == len(labels)
    assert len(labels) % 4 == 0, "1 局あたり 4 席ぶんのサンプルが出るはず"
    # 同じ局の 4 席は互いに異なる順位を持つ
    assert sorted(labels[:4]) == [0, 1, 2, 3]
