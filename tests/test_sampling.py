"""方策サンプリングの回帰テスト (PPO の重要度比が壊れないことを保証する)"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from models import directml_safe_masked_sample, masked_log_probs

try:
    import torch_directml

    DEVICES = [torch.device("cpu")]
    if torch_directml.is_available():
        DEVICES.append(torch_directml.device())
except ImportError:  # pragma: no cover
    DEVICES = [torch.device("cpu")]


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_sampler_never_returns_a_masked_action(device):
    """
    回帰テスト: torch.distributions.Categorical は DirectML 上でマスク済みの
    非合法アクションを返すことがあり、返り値の log_prob が
    log(float32 eps) = -15.94 に張り付いていた。
    その結果ロールアウトの行動が方策からのサンプルでなくなり、
    PPO の重要度比が第0エポックからクリップ上限 (exp(5) ≈ 148) に飽和していた。
    """
    torch.manual_seed(0)
    logits = torch.randn(512, 54, device=device) * 3.0
    mask = (torch.rand(512, 54, device=device) < 0.15).float()
    mask[:, 0] = 1.0  # 必ず 1 つは合法にする

    actions, log_probs = directml_safe_masked_sample(logits, mask)
    chosen_legal = mask.gather(1, actions.unsqueeze(1)).squeeze(1)
    assert int((chosen_legal == 0).sum()) == 0, "非合法アクションがサンプルされた"
    assert float(log_probs.min()) > -30.0, "log_prob がクリップ値に張り付いている"


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: str(d))
def test_sampling_log_prob_matches_the_update_path(device):
    """
    サンプリング時に記録する log_prob と、更新時に再計算する log_prob が
    同一の式・同一の値であること (= 第0エポックの重要度比が 1.0 になること)。
    """
    torch.manual_seed(1)
    logits = torch.randn(256, 54, device=device)
    mask = (torch.rand(256, 54, device=device) < 0.3).float()
    mask[:, 0] = 1.0

    actions, sampled_log_probs = directml_safe_masked_sample(logits, mask)

    # 更新側と同じ経路で再計算する
    log_probs_all, _ = masked_log_probs(logits, mask)
    classes = torch.arange(54, device=device).unsqueeze(0)
    one_hot = (actions.unsqueeze(1) == classes).to(torch.float32)
    recomputed = (log_probs_all * one_hot).sum(dim=-1)

    ratio = torch.exp(recomputed - sampled_log_probs)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5), (
        f"重要度比が 1.0 になっていません: mean={float(ratio.mean()):.4f}"
    )


def test_masked_log_probs_suppresses_illegal_actions():
    logits = torch.zeros(1, 54)
    mask = torch.zeros(1, 54)
    mask[0, [3, 7]] = 1.0
    log_probs, _ = masked_log_probs(logits, mask)
    probs = log_probs.exp()
    assert probs[0, 3] == pytest.approx(0.5, abs=1e-4)
    assert probs[0, 7] == pytest.approx(0.5, abs=1e-4)
    assert float(probs[0, [i for i in range(54) if i not in (3, 7)]].max()) < 1e-6


def test_sampler_distribution_is_unbiased():
    """Gumbel-max が正しい多項分布を再現していること"""
    torch.manual_seed(2)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    mask = torch.ones(1, 4)
    target = F.softmax(logits, dim=-1)[0].numpy()

    counts = np.zeros(4)
    batch = logits.repeat(40000, 1)
    actions, _ = directml_safe_masked_sample(batch, mask.repeat(40000, 1))
    for a in actions.numpy():
        counts[a] += 1
    empirical = counts / counts.sum()
    assert np.abs(empirical - target).max() < 0.01, f"{empirical} vs {target}"


def _load_ppo_module():
    """__main__ ブロックを実行せずに rl_ppo_trainer をモジュールとして読む"""
    import types

    with open("rl_ppo_trainer.py", encoding="utf-8") as fh:
        src = fh.read().split('if __name__ == "__main__":')[0]
    mod = types.ModuleType("rl")
    mod.__dict__["__name__"] = "rl"
    exec(compile(src, "rl_ppo_trainer.py", "exec"), mod.__dict__)
    return mod


def _trust_mask_for(policy_out_weight):
    import actions as A

    rl = _load_ppo_module()
    net = rl.SmartMahjongMultiTaskNet(input_channels=256, num_blocks=1)
    net.policy_out.weight.data = policy_out_weight
    trainer = rl.PPOKLPenaltyTrainer.__new__(rl.PPOKLPenaltyTrainer)
    trainer.device = torch.device("cpu")
    trainer.sl_model = net
    return trainer._build_kl_trust_mask(), A


def test_kl_anchor_trusts_healthy_declaration_rows():
    """
    回帰テスト: 宣言系 (立直/ロン/ツモ/パス) を KL 錨定から無条件に外してはならない。

    旧コードは 48..53 を固定で除外していた。理由は「旧データセットに reach/hora/pass
    サンプルが無く SL 事前分布が死んでいるから」で、当時は正しかった。
    データセット修正後もそのままだと、**最も崩れやすい宣言系に錨が無い** 状態で
    PPO を回すことになり、和了しない / 鳴きすぎる方策へ簡単に崩れうる。
    判定は固定リストではなく、実際の重みから行うこと。
    """
    torch.manual_seed(0)
    healthy = torch.randn(54, 1024) * 0.05  # 全行が同程度のノルム
    mask, A = _trust_mask_for(healthy)
    assert mask.sum() == 54, "健全なベースラインでは全 54 次元を錨定に使うべき"
    for action in A.DECLARATION_ACTIONS:
        assert mask[action] == 1.0, A.ACTION_NAMES[action]


def test_kl_anchor_still_excludes_dead_declaration_rows():
    """死行が残っている場合は従来どおりその次元だけ除外されること"""
    torch.manual_seed(0)
    weight = torch.randn(54, 1024) * 0.05
    import actions as A0

    weight[A0.RON] *= 0.01  # ロン行だけ死んでいる状態を作る
    mask, A = _trust_mask_for(weight)
    assert mask[A.RON] == 0.0, "死行は錨定から外すべき"
    assert mask[A.RIICHI] == 1.0, "健全な次元まで巻き添えで外してはいけない"
    assert mask.sum() == 53
