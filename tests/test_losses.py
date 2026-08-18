"""損失関数の回帰テスト"""

import torch

from models import directml_safe_weighted_bce
from supervised_trainer import masked_cross_entropy


def test_label_smoothing_does_not_explode_on_masked_classes():
    """
    回帰テスト: F.cross_entropy(masked_logits, target, label_smoothing=eps) は
    スムージング質量を **全 54 クラス** に配るため、非合法クラスの log 確率 -1e9 を
    拾って損失が eps * 1e9 ≈ 2e7 に爆発する (実測 1.69e7)。
    スムージングの台は合法手に限定しなければならない。
    """
    torch.manual_seed(0)
    logits = torch.randn(8, 54)
    mask = torch.zeros(8, 54)
    mask[:, [1, 5, 9, 20]] = 1.0
    target = torch.tensor([1, 5, 9, 20] * 2)

    for eps in (0.0, 0.02, 0.1):
        loss, _ = masked_cross_entropy(logits, mask, target, label_smoothing=eps)
        assert torch.isfinite(loss), eps
        assert float(loss) < 10.0, f"label_smoothing={eps} で損失が爆発している: {float(loss)}"


def test_masked_cross_entropy_rewards_the_correct_action():
    logits = torch.full((1, 54), -5.0)
    logits[0, 3] = 10.0
    mask = torch.zeros(1, 54)
    mask[0, [3, 8]] = 1.0
    correct, _ = masked_cross_entropy(logits, mask, torch.tensor([3]))
    wrong, _ = masked_cross_entropy(logits, mask, torch.tensor([8]))
    assert float(correct) < 0.01
    assert float(wrong) > 10.0


def test_masked_cross_entropy_ignores_illegal_logits():
    """非合法手のロジットをいくら動かしても損失は変わらないこと"""
    torch.manual_seed(1)
    logits = torch.randn(4, 54)
    mask = torch.zeros(4, 54)
    mask[:, [0, 2, 7]] = 1.0
    target = torch.tensor([0, 2, 7, 0])
    base, _ = masked_cross_entropy(logits, mask, target, label_smoothing=0.02)

    perturbed = logits.clone()
    perturbed[:, 30:] += 100.0  # 非合法側だけ大きく動かす
    after, _ = masked_cross_entropy(perturbed, mask, target, label_smoothing=0.02)
    assert torch.allclose(base, after, atol=1e-5)


def test_weighted_bce_upweights_positives():
    logits = torch.zeros(1, 4)
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    plain = directml_safe_weighted_bce(logits, targets, pos_weight=1.0)
    weighted = directml_safe_weighted_bce(logits, targets, pos_weight=20.0)
    assert float(weighted) > float(plain)
    assert torch.isfinite(weighted)
