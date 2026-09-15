"""danger 頭の出力を **尖らせて** から罰にする口を足す。

【なぜ 2026-08-30】
第十段で分かったこと: AUC が同じでも順位は 11 倍違う。
  無作為に劣化させたオラクル keep=0.8 : AUC 0.910 -> 順位 -0.1896
  本物の danger 頭 (山、λ=4)          : AUC 0.9074 -> 順位 -0.0171
違いは分布の形。オラクルは疎で確信があり (少数の牌に 1.0/0.6、他は 0)、
danger 頭は弥漫していて確信が無い (中央値 0.0012)。

sharpen_probe.py の離線測定では、順序を保ったまま形だけ尖らせると
1 手あたりの危険度削減の効率が 8.9 -> 19.5 と **2.2 倍** になった。
AUC はむしろ 0.913 -> 0.728 に落ちる。**AUC は正しい尺度ではない。**

【やること】聴牌頭が「その家は聴牌」と言う家について、
danger 頭の上位 k 牌を立て、残りを 0 にする。順序は頭のものをそのまま使う。

【なぜ環境変数か】apply_degrade_patch.py と同じ理由。
worker まで引数を通すと関数 3 つの署名を変えることになるが、
spawn で渡る環境変数なら触るのは 2 箇所で済み、
既定 (k=0) では従来と 1 bit も変わらない。
"""

from __future__ import annotations

import io
import shutil
import sys

TARGET = "rl_ppo_trainer.py"

A1 = "class PolicyInferenceWrapper(nn.Module):"
B1 = '''# 【danger を尖らせる 2026-08-30】既定の 0 では何も起きない (従来と同じ)。
# DANGER_SHARPEN_K=8 なら、聴牌と判定された家について danger 上位 8 牌を
# DANGER_SHARPEN_VAL (既定 0.8) に立て、残りを 0 にする。
# 第十段の結論: 順位を決めているのは AUC ではなく分布の形である。
_SHARPEN_K = int(os.environ.get("DANGER_SHARPEN_K", "0"))
_SHARPEN_VAL = float(os.environ.get("DANGER_SHARPEN_VAL", "0.8"))
_SHARPEN_TENPAI_TH = float(os.environ.get("DANGER_SHARPEN_TENPAI_TH", "0.5"))


class PolicyInferenceWrapper(nn.Module):'''

A2 = "            d34 = torch.sigmoid(danger.float()).reshape(danger.shape[0], 3, 34).sum(1)"
B2 = '''            if _SHARPEN_K > 0:
                # 順序は頭のものを使い、形だけオラクル風 (疎で確信がある) にする。
                # jit.trace を通すので topk と scatter で書く (索引代入は不可)。
                _d3 = torch.sigmoid(danger.float()).reshape(danger.shape[0], 3, 34)
                _tp3 = torch.sigmoid(tenpai.float())
                _, _ti = torch.topk(_d3, _SHARPEN_K, dim=2)
                _m = torch.zeros_like(_d3).scatter(2, _ti, 1.0)
                _g = (_tp3 > _SHARPEN_TENPAI_TH).to(_d3.dtype).unsqueeze(2)
                d34 = (_m * _g * _SHARPEN_VAL).sum(1)
            else:
                d34 = torch.sigmoid(danger.float()).reshape(danger.shape[0], 3, 34).sum(1)'''


def main() -> None:
    src = io.open(TARGET, encoding="utf-8").read()
    if "_SHARPEN_K" in src:
        print("既に適用済み。何もしない。")
        return
    for i, (a, _) in enumerate(((A1, B1), (A2, B2)), 1):
        c = src.count(a)
        if c != 1:
            sys.exit(f"錨 {i} が {c} 箇所で見つかった (1 箇所でないと危ない)")
    shutil.copy(TARGET, TARGET + ".bak_sharpen")
    io.open(TARGET, "w", encoding="utf-8").write(src.replace(A1, B1).replace(A2, B2))
    print("2 箇所を置換した。控えは " + TARGET + ".bak_sharpen")


if __name__ == "__main__":
    main()
