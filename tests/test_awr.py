"""AWR の重み付けの検証。

data_v3/ には触らない。SL の学習中に同じデータへ探針をかけると dataloader の
worker を潰すことが分かっているため (2026-08-23 に 5 連続クラッシュ)。
ここで確かめたいのは重み付けの算術であって、牌譜の中身ではない。
"""

from __future__ import annotations

import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from awr import (  # noqa: E402
    advantage_weights, awr_policy_loss, beta_for_target_ess,
    ess_fraction, masked_log_prob, predicted_ess,
)


def test_uniform_advantage_gives_flat_weights():
    """優位性が全て同じなら重みは平ら = 実効サンプル数は満点。

    この場合 AWR はただの模倣 (SL) に退化する。境界として正しい。
    """
    w = advantage_weights(torch.full((1000,), 0.7), beta=1.0)
    assert torch.allclose(w, torch.ones_like(w), atol=1e-5)
    assert abs(ess_fraction(w) - 1.0) < 1e-5


def test_weights_normalized_to_mean_one():
    """beta を変えても損失の大きさが変わらないよう、重みの平均は常に 1。

    これが崩れると beta の掃引が学習率の掃引と混ざって解釈できなくなる。
    """
    adv = torch.randn(4096)
    for beta in (0.3, 0.7, 1.0, 2.0, 5.0):
        w = advantage_weights(adv, beta)
        assert abs(float(w.mean()) - 1.0) < 1e-4, f"beta={beta}"


def test_ess_matches_closed_form():
    """ESS/N = exp(-(sigma/beta)^2) が実測と合うこと。

    beta を決める根拠そのものなので、ここがずれると beta 選定の全体が崩れる。
    """
    torch.manual_seed(0)
    sigma = 1.0
    adv = torch.randn(400_000) * sigma
    for beta in (0.7, 1.0, 1.5, 2.0):
        measured = ess_fraction(advantage_weights(adv, beta, clip=50.0))
        expected = predicted_ess(sigma, beta)
        assert abs(measured - expected) < 0.02, (
            f"beta={beta}: 実測 {measured:.3f} vs 解析 {expected:.3f}")


def test_beta_solver_round_trips():
    """beta_for_target_ess と predicted_ess が互いの逆になっていること。"""
    for target in (0.1, 0.3, 0.5, 0.8):
        beta = beta_for_target_ess(1.0, target)
        assert abs(predicted_ess(1.0, beta) - target) < 1e-9


def test_reproduces_probe_measurement():
    """探針の実測 (beta=0.5 -> ESS 1.8%) を再現すること。

    sigma ~ 1.0 という推定はこの 1 点から逆算したものなので、
    往復して同じ数字に戻ることを確認しておく。
    """
    assert abs(predicted_ess(1.0, 0.5) - 0.018) < 0.002
    # 逆向き: ESS 1.8% を狙う beta は 0.5 付近
    assert abs(beta_for_target_ess(1.0, 0.018) - 0.5) < 0.01


def test_smaller_beta_discards_more_data():
    """beta を小さくするほど実効サンプル数が減る (単調)。"""
    torch.manual_seed(1)
    adv = torch.randn(50_000)
    ess = [ess_fraction(advantage_weights(adv, b, clip=50.0))
           for b in (0.3, 0.5, 1.0, 2.0, 4.0)]
    assert ess == sorted(ess), f"単調でない: {ess}"
    assert ess[0] < 0.05 and ess[-1] > 0.9


def test_masked_log_prob_ignores_illegal_actions():
    """非合法手は台から外れること。

    合法手が 1 つだけなら、その手の log 確率は必ず 0 (確率 1) になる。
    """
    logits = torch.tensor([[5.0, 3.0, -2.0, 9.0]])
    legal = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    target = torch.tensor([0])
    assert abs(float(masked_log_prob(logits, legal, target))) < 1e-5


def test_masked_log_prob_matches_manual_softmax():
    """合法手が複数のとき、手計算の log_softmax と一致すること。"""
    logits = torch.tensor([[2.0, 1.0, 4.0]])
    legal = torch.tensor([[1.0, 1.0, 0.0]])       # 3 番目は非合法
    target = torch.tensor([0])
    expected = math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(1.0)))
    assert abs(float(masked_log_prob(logits, legal, target)) - expected) < 1e-5


def test_awr_loss_detaches_weights():
    """重みに勾配を通さないこと。

    通してしまうと「優位性を大きく見せる」方向に価値頭が引っ張られ、
    AWR が重み付き模倣ではなくなる。
    """
    logits = torch.randn(32, 8, requires_grad=True)
    legal = torch.ones(32, 8)
    target = torch.randint(0, 8, (32,))
    adv = torch.randn(32, requires_grad=True)
    loss, _ = awr_policy_loss(logits, legal, target, adv, beta=1.0)
    loss.backward()
    assert adv.grad is None or torch.allclose(adv.grad, torch.zeros_like(adv.grad))
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_awr_loss_upweights_good_actions():
    """優位性の高い手のほうが強く学習されること (AWR の存在意義そのもの)。

    2 サンプルだけ用意し、優位性が高いほうの手の logit に乗る勾配が
    大きいことを確かめる。
    """
    logits = torch.zeros(2, 4, requires_grad=True)
    legal = torch.ones(2, 4)
    target = torch.tensor([0, 1])
    adv = torch.tensor([2.0, -2.0])               # 1 件目が良い手
    loss, _ = awr_policy_loss(logits, legal, target, adv, beta=1.0)
    loss.backward()
    g_good = float(logits.grad[0, 0].abs())
    g_bad = float(logits.grad[1, 1].abs())
    assert g_good > g_bad * 5, f"良い手の勾配 {g_good:.4f} vs 悪い手 {g_bad:.4f}"


def test_stats_reported_for_beta_selection():
    """beta を判断するための計器が揃っていること。"""
    adv = torch.randn(256)
    _, stats = awr_policy_loss(torch.randn(256, 10), torch.ones(256, 10),
                               torch.randint(0, 10, (256,)), adv, beta=1.0)
    for key in ("awr_ess", "awr_w_max", "awr_w_median",
                "awr_adv_mean", "awr_adv_sd", "awr_clip_frac"):
        assert key in stats, f"{key} が無い"
    assert 0.0 < stats["awr_ess"] <= 1.0


def test_clip_bounds_extreme_weights():
    """外れ値があっても重みが発散しないこと。

    A の sd は約 1.0 だが、稀に大きな値が来る。clip が無いと
    exp が fp32 で溢れて、その 1 件が batch 全体を支配する。
    """
    adv = torch.cat([torch.zeros(999), torch.tensor([500.0])])
    w = advantage_weights(adv, beta=0.1, clip=10.0)
    assert torch.isfinite(w).all()
    assert abs(float(w.mean()) - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# 優位性の帰属を測る道具 (awr_trainer)。ここも data_v3/ には触らない。
# ---------------------------------------------------------------------------
import numpy as np  # noqa: E402

from awr_trainer import (  # noqa: E402
    _td_residual, _within_group_effect, _within_group_var,
)


def test_within_group_var_zero_when_constant_per_group():
    """群ごとに一定なら群内分散は 0 = 全分散は群間だけ。

    A_mc = R - V で V を定数にした極端な場合がこれ。R は局で共有されるので
    「局しか区別できない」状態そのもの。
    """
    x = np.array([1.0, 1.0, 1.0, 5.0, 5.0])
    g = np.array([0, 0, 0, 1, 1])
    assert _within_group_var(x, g) < 1e-12


def test_within_group_var_equals_total_when_one_group():
    """群が 1 つなら群内分散 = 全分散。"""
    x = np.random.default_rng(0).normal(size=500)
    g = np.zeros(500, dtype=np.int64)
    assert abs(_within_group_var(x, g) - x.var()) < 1e-10


def test_td_residual_chains_within_seat_and_uses_R_at_end():
    """delta_t = V(s_{t+1}) - V(s_t)、席の最後だけ R - V(s_T)。

    局を跨いで繋いでしまうと、配牌のリセットを「この 1 手の効果」として
    数えてしまう。局 1 の最後が局 2 の先頭に繋がっていないことを確かめる。
    """
    V = np.array([1.0, 2.0, 4.0, 10.0, 20.0])
    R = np.array([5.0, 5.0, 5.0, 30.0, 30.0])
    seat = np.array([100, 100, 100, 200, 200])
    step = np.array([0, 1, 2, 0, 1])
    order = np.lexsort((step, seat))
    delta = _td_residual(V, R, seat, order)
    # 局1: 2-1, 4-2, R-4 = 1, 2, 1   局2: 20-10, R-20 = 10, 10
    assert np.allclose(delta, [1.0, 2.0, 1.0, 10.0, 10.0])


def test_td_residual_handles_shuffled_input():
    """入力の並びが崩れていても、キーで並べ直せば同じ結果になること。

    data_builder は imap_unordered なので牌譜どうしの順序は保証されない。
    """
    V = np.array([1.0, 2.0, 4.0, 10.0, 20.0])
    R = np.array([5.0, 5.0, 5.0, 30.0, 30.0])
    seat = np.array([100, 100, 100, 200, 200])
    step = np.array([0, 1, 2, 0, 1])
    perm = np.array([3, 0, 4, 2, 1])
    Vp, Rp, sp, tp = V[perm], R[perm], seat[perm], step[perm]
    delta = _td_residual(Vp, Rp, sp, np.lexsort((tp, sp)))
    assert np.allclose(delta[np.argsort(perm)], [1.0, 2.0, 1.0, 10.0, 10.0])


def test_within_group_effect_cancels_between_group_shift():
    """局ごとの底上げ (放銃局は R が低い) を完全に相殺すること。

    これが本命の検定。局を跨いだ比較だと「放銃した局は R が低い」だけで
    差が出てしまい、1 手を見ているのか局を見ているのか区別できない。
    ここでは局ごとに大きなオフセットを乗せた上で、局内の真の効果 (-1.0) を
    取り出せるかを見る。
    """
    rng = np.random.default_rng(3)
    sig, hit, gid = [], [], []
    for g in range(200):
        offset = rng.normal(0, 50.0)          # 局ごとの巨大なばらつき
        for j in range(6):
            is_hit = j < 2
            sig.append(offset + (-1.0 if is_hit else 0.0) + rng.normal(0, 0.1))
            hit.append(is_hit)
            gid.append(g)
    res = _within_group_effect(np.array(sig), np.array(hit), np.array(gid),
                               np.ones(len(sig), dtype=bool))
    assert res is not None
    diff, z, npair = res
    assert npair == 200
    assert abs(diff - (-1.0)) < 0.05, f"局間の差を消せていない: {diff}"
    assert z < -20


def test_within_group_effect_reports_none_signal():
    """局内に真の効果が無ければ z が有意にならないこと (偽陽性を出さない)。"""
    rng = np.random.default_rng(4)
    sig, hit, gid = [], [], []
    for g in range(200):
        offset = rng.normal(0, 50.0)
        for j in range(6):
            sig.append(offset + rng.normal(0, 1.0))
            hit.append(j < 2)
            gid.append(g)
    _, z, _ = _within_group_effect(np.array(sig), np.array(hit), np.array(gid),
                                   np.ones(len(sig), dtype=bool))
    assert abs(z) < 3.0, f"信号が無いのに有意になった: z={z}"


def test_within_group_effect_needs_enough_pairs():
    """比較できる局が少なすぎるときは None を返すこと (偶然を報告しない)。"""
    sig = np.array([1.0, 2.0, 3.0, 4.0])
    hit = np.array([True, False, True, False])
    gid = np.array([0, 0, 1, 1])
    assert _within_group_effect(sig, hit, gid, np.ones(4, dtype=bool)) is None
