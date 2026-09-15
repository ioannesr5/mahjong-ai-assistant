"""オラクルの危険度を **狙った精度まで劣化させる** 口を足す。

【何のために 2026-08-30】
第三十五章の残した問い: danger 頭の AUC が 0.77 から上がったら順位はどう動くか。
今あるのは AUC≈0.77 (予測) と 1.0 (真値) の両端だけで、間が無い。
SL の作り直しは 152 時間かかるので、傾きを知らずに着手すべきではない。

【混合ではだめだった】真値と予測を α で混ぜる案は測って捨てた。
真値は疎で振幅が大きく (0 / 0.6 / 1.0)、予測は薄く広がった小さい値 (中央値 0.0012)。
α=0.1 混ぜただけで AUC が 0.77 -> 0.94 に飛び、α=0.25 で 0.99。
**中間が潰れていて目盛りにならない。**

【この劣化のやり方】各聴牌者について確率 keep で本当の待ちを残し、
1-keep で **同じ枚数の無関係な牌** に差し替える。分布の形 (疎で振幅が大きい) は
保たれるので、真値と同じ土俵で強さだけを落とせる。AUC はおよそ 0.5 + 0.5*keep。

【内蔵の検算】keep を AUC 0.77 相当 (keep≈0.54) に置いた走行が、
予測 (pred) とほぼ同じ順位を出すかどうかを見る。
出れば「誤りの構造は効かない = この曲線は本物の改善にも当てはまる」、
大きく外れれば「無作為な誤りと本物の誤りは別物 = 曲線は当てにならない」。
**どちらに転んでも分かることがある。**

【なぜ環境変数か】引数を worker まで通すと関数 3 つの署名を変えることになる。
spawn で渡る環境変数なら **触るのは 3 箇所** で済み、既定 (keep=1.0) では
今までと 1 bit も変わらない。
"""

from __future__ import annotations

import io
import shutil
import sys

TARGET = "rl_ppo_trainer.py"

# ---- 1. モジュール級の設定を _true_danger34 の直前に置く ----
A1 = "def _true_danger34(env, shanten_calc):"
B1 = '''# 【オラクルの劣化 2026-08-30】既定の 1.0 では劣化しない (従来と完全に同じ)。
# ORACLE_DEGRADE_KEEP=0.6 なら、各聴牌者の待ちを 40% の確率で
# 同じ枚数の無関係な牌に差し替える。AUC はおよそ 0.5 + 0.5*keep になる。
_ORACLE_KEEP = float(os.environ.get("ORACLE_DEGRADE_KEEP", "1.0"))
_ORACLE_RNG = None


def _degrade_waits(w, rng):
    """待ちの枚数を保ったまま、無関係な牌に移す。分布の形を壊さないため。"""
    k = int(w.sum())
    out = np.zeros(34, dtype=w.dtype)
    if k > 0:
        out[rng.choice(34, size=min(k, 34), replace=False)] = 1.0
    return out


def _true_danger34(env, shanten_calc):'''

# ---- 2. 危険度を足す所に劣化を挟む ----
A2 = """        if w.any():
            d += w * (1.0 if env.seats[seat].is_riichi else 0.6)"""
B2 = """        if w.any():
            if _ORACLE_KEEP < 1.0 and _ORACLE_RNG is not None:
                if _ORACLE_RNG.random() > _ORACLE_KEEP:
                    w = _degrade_waits(w, _ORACLE_RNG)
            d += w * (1.0 if env.seats[seat].is_riichi else 0.6)"""

# ---- 3. worker ごとに乱数を固定する (再現性のため pid は使わない) ----
A3 = """    from mahjong.shanten import Shanten
    _shanten_for_oracle = Shanten()"""
B3 = """    from mahjong.shanten import Shanten
    _shanten_for_oracle = Shanten()
    # 劣化の乱数は worker_id だけで決める。pid を使うと走るたびに変わって
    # 対応のある比較ができなくなる。
    if _ORACLE_KEEP < 1.0:
        globals()["_ORACLE_RNG"] = np.random.default_rng(970000 + worker_id)"""


def main() -> None:
    src = io.open(TARGET, encoding="utf-8").read()
    if "_ORACLE_KEEP" in src:
        print("既に適用済み。何もしない。")
        return
    for i, (a, _) in enumerate(((A1, B1), (A2, B2), (A3, B3)), 1):
        c = src.count(a)
        if c != 1:
            sys.exit(f"錨 {i} が {c} 箇所で見つかった (1 箇所でないと危ない)")
    shutil.copy(TARGET, TARGET + ".bak_degrade")
    out = src.replace(A1, B1).replace(A2, B2).replace(A3, B3)
    io.open(TARGET, "w", encoding="utf-8").write(out)
    print("3 箇所すべてを置換した。控えは " + TARGET + ".bak_degrade")


if __name__ == "__main__":
    main()
