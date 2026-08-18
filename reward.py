"""
報酬関数 (Reward function)

【設計方針】
旧実装は環境ラッパーと worker の 2 箇所に報酬計算が散らばり、
局収支・順位ボーナス・立直ボーナス・向聴進速・受入れが 1 つのスカラーに
潰れて記録されていた。そのため「何が学習を動かしているのか」を切り分けられず、
報酬の設計ミス (下記) にも気付けなかった。

修正点:
  1. 立直の無条件ボーナス +0.1 を撤去。
     そもそも action_id==46 (= MINKAN) に付いており立直ではなかったうえ、
     満貫ツモ ≈ +0.8 に対して +0.1 は大きすぎ、濫立直を誘発する。
  2. 受入れ (ukeire) シェーピングに phase ゲートを追加。
     向聴シェーピングにはゲートがあったのに受入れには無く、
     「純粋 RL」を謳う Phase 3 でもヒューリスティックが効き続けていた。
  3. 全ての報酬成分を個別に記録し、CSV に出せるようにした。
  4. 半荘終了時の順位ボーナスと、局ごとの素点はここで一元的に計算する。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RewardConfig:
    """全ての報酬係数。実験のたびに書き換えるのではなく、設定として保存すること。"""

    # 報酬の定義。
    #   "points" : 局収支 x hand_payoff_scale + 半荘終了時の順位ボーナス (従来)
    #   "grp"    : 期待順位点の変化 EV(局後) - EV(局前) を各局の報酬にする
    #
    # "points" の問題は「東1局の 2000 点」と「オーラス3着目で2着に浮上する 2000 点」が
    # 同じ報酬になること。麻雀の目的関数は順位なので、これでは着順打法が学習できない。
    # "grp" は全局にわたって telescope するため、合計は必ず
    # 「最終順位点 - 開始時の期待値」に一致する = 順位を密な報酬へ正しく分解できる。
    mode: str = "grp"

    # 局終了時の素点変動 (点) をこの倍率で報酬にする。満貫直撃 ≈ 8000 点 -> 0.8
    hand_payoff_scale: float = 1.0 / 10000.0
    # 半荘終了時の順位ボーナス (ウマ)。4 位の罰を重くして避 4 の本能を作る
    rank_bonus: tuple[float, float, float, float] = (1.2, 0.3, -0.1, -1.8)
    # --- 補助シェーピング -------------------------------------------------
    # 【実測に基づく再調整】旧設定 (shanten 0.02 / ukeire 0.0005) で 1 半荘あたりの
    # 累積を測ったところ shanten=+0.49、ukeire=+7.33 に対し、本来の目的である
    # GRP 報酬は +0.49 しかなかった。つまり受入れシェーピングが真の目的関数の
    # **15 倍** の強さで方策を引っ張っており、「牌効率だけ良くて順位を取らない AI」に
    # なる構造だった。順位点のレンジ (±1.8) に対して補助信号は 1 割程度に抑える。
    #
    # 目安: 1 半荘あたりの累積が shanten ≈ 0.15、ukeire ≈ 0.15 になるよう較正した値。
    shanten_weight: dict[int, float] = field(default_factory=lambda: {1: 6e-3, 2: 2e-3, 3: 0.0})
    ukeire_weight: dict[int, float] = field(default_factory=lambda: {1: 1e-5, 2: 3e-6, 3: 0.0})
    # 非合法手のペナルティ。マスクが正しければ発生しないはずの値
    illegal_penalty: float = -1.0

    def shanten_scale(self, phase: int) -> float:
        return self.shanten_weight.get(phase, 0.0)

    def ukeire_scale(self, phase: int) -> float:
        return self.ukeire_weight.get(phase, 0.0)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "hand_payoff_scale": self.hand_payoff_scale,
            "rank_bonus": list(self.rank_bonus),
            "shanten_weight": dict(self.shanten_weight),
            "ukeire_weight": dict(self.ukeire_weight),
            "illegal_penalty": self.illegal_penalty,
        }


COMPONENTS = ("payoff", "rank", "grp", "shanten", "ukeire", "illegal")


class RewardDecomposition:
    """報酬成分ごとの累積値。worker からトレーナへ持ち帰って CSV に落とす。"""

    def __init__(self):
        self.totals: Counter = Counter()

    def add(self, component: str, value: float) -> float:
        if value:
            self.totals[component] += float(value)
        return float(value)

    def snapshot(self) -> dict[str, float]:
        return {name: float(self.totals.get(name, 0.0)) for name in COMPONENTS}

    def reset(self):
        self.totals.clear()


def rank_of(scores, seat: int = 0) -> int:
    """0 起点の順位 (同点は自分が上位)"""
    my_score = scores[seat]
    return sum(1 for i, s in enumerate(scores) if s > my_score or (s == my_score and i < seat))


def hanchan_rank_bonus(config: RewardConfig, final_scores) -> tuple[float, int]:
    rank = rank_of(final_scores, seat=0)
    return config.rank_bonus[min(rank, 3)], rank


def ukeire_count(shanten_calculator, tiles34: np.ndarray, discard_tile: int) -> int:
    """
    discard_tile を打った後の受入れ枚数を数える。

    注意: 自分の手牌しか見ていないので厳密な残り枚数ではない (山と他家の手は不明)。
    シェーピング用の近似指標であり、Phase 3 では 0 になるようゲートしてある。
    """
    tiles = tiles34.copy()
    if tiles[discard_tile] <= 0:
        return 0
    tiles[discard_tile] -= 1
    is_menzen = int(tiles.sum()) in (13, 14)
    try:
        base = shanten_calculator.calculate_shanten(
            tiles.tolist(), use_chiitoitsu=is_menzen, use_kokushi=is_menzen
        )
    except ValueError:
        return 0
    total = 0
    for tile_id in range(34):
        if tiles[tile_id] >= 4:
            continue
        tiles[tile_id] += 1
        try:
            if (
                shanten_calculator.calculate_shanten(
                    tiles.tolist(), use_chiitoitsu=is_menzen, use_kokushi=is_menzen
                )
                < base
            ):
                total += 4 - (int(tiles[tile_id]) - 1)
        except ValueError:
            pass
        tiles[tile_id] -= 1
    return total


def grp_hand_reward(evaluator, config: RewardConfig, info: dict, seat: int = 0) -> float:
    """
    1 局ぶんの GRP 報酬 = EV_順位点(局後) - EV_順位点(局前)。

    半荘が終わった局では「局後」の期待値の代わりに **実際の順位点** を使う。
    こうすると 1 半荘の報酬の総和が

        (実際の順位点) - EV(開始局面)

    に telescope し、方策は「最終順位点の最大化」を密な報酬として最適化できる。
    """
    before = info.get("kyoku_before")
    if before is None:
        return 0.0
    before_ev = evaluator.expected_placement(
        before["scores"], seat, before["bakaze"], before["kyoku"],
        before["honba"], before["kyotaku"], before["oya"],
    )

    after = info.get("kyoku_after")
    if after is None:
        final_scores = info.get("final_scores") or info.get("scores")
        if final_scores is None:
            return 0.0
        after_ev = config.rank_bonus[min(rank_of(final_scores, seat), 3)]
    else:
        after_ev = evaluator.expected_placement(
            after["scores"], seat, after["bakaze"], after["kyoku"],
            after["honba"], after["kyotaku"], after["oya"],
        )
    return float(after_ev - before_ev)
