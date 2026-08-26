"""AWR (advantage-weighted regression) の重み付け。

損失 = -log pi(a|s) * w      w = exp(A/beta) を batch 内で平均 1 に正規化
A    = R - V(s)              R = 0.5*局収支 + 0.5*順位点 (SL の value 目標と同配合)

【なぜ PPO ではなくこれか】
PPO は 12 組の単変数対照で全て SL の 2.50 を越えられなかった。原因は測定済みで、
逐局回報が本質的に予測不能なこと (上帝視角を足しても explained_var は +0.016)。
価値関数が効かない以上、優位性は運の写しになり、方策勾配は雑音になる。
AWR は環境と相互作用しない。既にある牌譜の中で「良かった手」に重みを寄せるだけなので、
自己対局の対称性からくる構造的なゼロ期待 (四家同策 -> E[順位] = 2.50) を踏まない。

【beta の決め方 — 走らせる前に解析で決まる】
w が log-normal なら実効サンプル数 (Kish) は閉じた形で出る。A ~ N(mu, sigma^2) のとき
    E[w]   = exp(mu/beta + sigma^2/(2 beta^2))
    E[w^2] = exp(2 mu/beta + 2 sigma^2/beta^2)
    ESS/N  = E[w]^2 / E[w^2] = exp(-(sigma/beta)^2)
mu が消えるのが要点で、**実効サンプル数は sigma/beta だけで決まる**。

探針の実測 (_awr_probe.py, beta=0.5 で ESS = 1.8%) を逆に解くと sigma ~ 1.0。
順位点の量綱 (-1.8 .. +1.2) と整合する。ここから:

    ESS 10% -> beta 0.66     ESS 50% -> beta 1.20
    ESS 30% -> beta 0.91     ESS 80% -> beta 2.12

つまり **beta=0.5 はデータの 98% を捨てていた**。偶然ではなく量綱が合っていない。
妥当な範囲は 1.0 ~ 2.0。beta を大きくすると重みが平らになり ただの模倣 (= SL) に
近づき、小さくすると少数の半荘だけで学ぶことになる。この綱引きが AWR の本質。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class IndexedSubset(Dataset):
    """元の Dataset の先頭 n 件だけを見せ、標本の索引も一緒に返す。

    【なぜ要るか】delta は事前計算した配列から索引で引く。
    DataLoader はランダム抽出なので、どの標本だったかが batch の中に
    残っていないと引けない。先頭 n 件に絞るのは、事前計算が
    全量に届かない (105M 件は 27 時間かかる) ため。

    【なぜ awr_trainer.py ではなくここに置くか】
    Windows の multiprocessing は spawn なので、DataLoader の worker に
    Dataset を pickle して渡す。`__main__` として走っているスクリプトの中で
    定義したクラスは、worker 側で読み直したときに別物になり
      PicklingError: it's not the same object as __main__.IndexedSubset
    で落ちる。import される側のモジュールに置けば同一性が保たれる。
    2026-08-27 に実際にこれで起動直後に落ちた。
    """

    def __init__(self, base, n: int):
        self.base, self.n = base, int(n)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        d = self.base[i]
        d["sample_index"] = np.int64(i)
        return d


def advantage_weights(adv: torch.Tensor, beta: float,
                      clip: float = 10.0) -> torch.Tensor:
    """AWR の重み exp(A/beta) を、batch 内で平均 1 に正規化して返す。

    平均 1 に揃えるのは、beta を変えても損失の大きさが変わらないようにするため。
    そうしないと beta の掃引が実質的な学習率の掃引と混ざって解釈できなくなる。

    clip は数値のため。A の sd は約 1.0 なので、beta=0.1 だと exp(10)=22026 まで
    伸び、fp32 でも簡単に効かなくなる。exp の前に最大値を引くのは softmax と同じ理由で、
    平均で割る時点で定数倍は約分されるため結果は変わらない。
    """
    z = torch.clamp(adv / beta, -clip, clip)
    w = torch.exp(z - z.max().detach())
    return w / w.mean().clamp(min=1e-8)


def ess_fraction(w: torch.Tensor) -> float:
    """実効サンプル数 (Kish) の割合。

    1.0 = 重みが平ら (全サンプルを使えている = ただの模倣)
    0 に近い = 少数のサンプルだけで学んでいる (大半を捨てている)

    **これが AWR の一等指標**。損失値ではなく、これを見て beta を決める。
    損失は重みの正規化で見かけ上いつも同じくらいになるので、beta の良し悪しを
    損失から読むことはできない。
    """
    n = w.numel()
    if n == 0:
        return 0.0
    return float((w.sum() ** 2) / (w.pow(2).sum().clamp(min=1e-12) * n))


def beta_for_target_ess(sigma: float, target_ess: float) -> float:
    """狙った実効サンプル比になる beta を解析で出す。

    ESS/N = exp(-(sigma/beta)^2) を beta について解いただけ。
    A の分布が正規から外れていれば当然ずれるので、あくまで初期値の目安。
    実際の値は学習中に ess_fraction() で測って確かめること。
    """
    if not 0.0 < target_ess < 1.0:
        raise ValueError(f"target_ess は (0,1) の範囲: {target_ess}")
    return sigma / math.sqrt(-math.log(target_ess))


def predicted_ess(sigma: float, beta: float) -> float:
    """beta を決めたときに期待される実効サンプル比 (正規近似)。"""
    return math.exp(-((sigma / beta) ** 2))


def masked_log_prob(logits: torch.Tensor, legal_mask: torch.Tensor,
                    target: torch.Tensor) -> torch.Tensor:
    """合法手だけを台とした log pi(a|s) を **サンプルごとに** 返す。

    supervised_trainer.masked_cross_entropy は .mean() 済みのスカラーを返すので
    重み付けに使えない。台を合法手に限る扱いはあちらと揃えてある。

    gather ではなく比較で one-hot を作るのは DirectML の scatter/gather 制約を
    避けるため (supervised_trainer 側も同じ理由で同じ書き方をしている)。
    """
    masked = logits + (1.0 - legal_mask) * -1e9
    log_probs = F.log_softmax(masked, dim=-1)
    classes = torch.arange(logits.size(-1), device=logits.device).unsqueeze(0)
    onehot = (target.unsqueeze(1) == classes).to(log_probs.dtype)
    return (log_probs * onehot).sum(dim=-1)


def awr_policy_loss(logits: torch.Tensor, legal_mask: torch.Tensor,
                    target: torch.Tensor, adv: torch.Tensor,
                    beta: float, clip: float = 10.0) -> tuple[torch.Tensor, dict]:
    """AWR の方策損失と、beta を判断するための計器を返す。

    重みは **勾配を通さない** (detach)。AWR は「重み付き模倣」であって、
    重みそのものを最適化する対象ではない。ここを detach し忘れると
    優位性を大きく見せる方向に価値頭が引っ張られる。
    """
    w = advantage_weights(adv, beta, clip).detach()
    logp = masked_log_prob(logits, legal_mask, target)
    loss = -(w * logp).mean()
    stats = {
        "awr_ess": ess_fraction(w),
        "awr_w_max": float(w.max()),
        "awr_w_median": float(w.median()),
        "awr_adv_mean": float(adv.mean()),
        "awr_adv_sd": float(adv.std()),
        "awr_clip_frac": float((adv / beta).abs().gt(clip).float().mean()),
    }
    return loss, stats
