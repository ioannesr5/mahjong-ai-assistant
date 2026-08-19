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


def _device_under_test():
    """DirectML があればそれを使う。この種の不具合は CPU では再現しない。"""
    try:
        import torch_directml

        if torch_directml.is_available():
            return torch_directml.device(), "DirectML"
    except ImportError:
        pass
    return torch.device("cpu"), "CPU"


def test_directml_safe_huber_matches_the_builtin():
    """手書き Huber が nn.SmoothL1Loss と値・勾配ともに一致することを保証する"""
    import torch.nn as nn

    from models import directml_safe_huber

    torch.manual_seed(0)
    for beta in (0.5, 1.0, 2.0):
        pred = torch.randn(512, requires_grad=True)
        target = torch.randn(512)
        ref = nn.SmoothL1Loss(beta=beta)(pred, target)
        mine = directml_safe_huber(pred, target, beta)
        assert torch.allclose(ref, mine, atol=1e-6), beta
        g_ref = torch.autograd.grad(ref, pred, retain_graph=True)[0]
        g_mine = torch.autograd.grad(mine, pred)[0]
        assert torch.allclose(g_ref, g_mine, atol=1e-6), beta

    for reduction, fn in (("sum", torch.sum), ("none", lambda x: x)):
        pred = torch.randn(64)
        target = torch.randn(64)
        got = directml_safe_huber(pred, target, 1.0, reduction=reduction)
        want = fn(nn.SmoothL1Loss(beta=1.0, reduction="none")(pred, target))
        assert torch.allclose(got, want, atol=1e-6), reduction


def test_no_module_uses_the_builtin_smooth_l1_loss():
    """
    回帰テスト (この不具合で数日ぶんの学習が無駄になった)。

    nn.SmoothL1Loss / F.smooth_l1_loss を DirectML 上で使うと、前向きの損失値は
    正しいまま **同じグラフ内の勾配だけが潰れる**。実測 (39M パラメータ、実データ、
    他は一行も変えない A/B):

        directml_safe_huber : val_loss 2.555 -> 2.092 (打牌一致率 0.468)
        F.smooth_l1_loss    : val_loss 3.046 -> 3.716 (打牌一致率 0.056)

    Adam は勾配の大きさに不変なので、潰れた勾配でも学習率どおりに更新を続ける。
    そのため「学習は進んでいるように見えるのに損失が単調増加する」という
    極めて紛らわしい壊れ方をする。

    小さなモデルでは再現しないため単体テストで挙動を捉えるのが難しい。
    代わりに「プロジェクト内で内蔵版を使っていないこと」を機械的に保証する。
    """
    import ast
    import pathlib

    banned = {"smooth_l1_loss", "SmoothL1Loss"}
    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = []
    for path in sorted(root.glob("*.py")):
        # ast を使うので docstring やコメントでの言及は自動的に除外される
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.Name):
                name = node.id
            if name in banned:
                offenders.append(f"{path.name}:{getattr(node, 'lineno', '?')}: {name}")
    assert not offenders, (
        "DirectML で壊れる内蔵 Huber を使っている箇所がある。"
        " models.directml_safe_huber に置き換えること: " + ", ".join(offenders)
    )
