"""第十三段のコードを、合成データだけで検算する。本物の h5 には触らない。

【何を確かめるか】
 1. gather34 の牌 id 対応が feature_extractor.py の詰め方と一致するか
 2. 各 variant が形として通るか (B,102 を返すか)
 3. 学習の輪が本当に学習しているか (**乱数のせいで何も起きていない**状態を弾く)
 4. precision_table / auc が定義どおりか (答えの分かる入力で)
"""
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, "C:/Users/57680/mahjong-ai-assistant")
os.chdir("C:/Users/57680/mahjong-ai-assistant")

import head_probe as hp

ok = True


def check(name, cond, extra=""):
    global ok
    print(f"  [{'OK' if cond else '★NG'}] {name} {extra}")
    if not cond:
        ok = False


print("=== 1. gather34 の牌 id 対応 ===")
# feature_extractor: (256,34) -> pad で (256,36) -> reshape (256,4,9)
# なので牌 id i は平坦化 i 番目。逆写像が同じか、id を値に埋めて確かめる。
flat = np.full((1, 3, 36), -1.0, dtype=np.float32)
for seat in range(3):
    for tid in range(34):
        flat[0, seat, tid] = seat * 100 + tid
x = torch.from_numpy(flat.reshape(1, 3, 4, 9))
g = hp.gather34(x).numpy().reshape(3, 34)
expect = np.array([[s * 100 + t for t in range(34)] for s in range(3)], dtype=np.float32)
check("34 枚の並びが復元される", np.array_equal(g, expect))
check("パディングの 2 マスが混ざっていない", not (g == -1.0).any())

print("=== 2. precision_table の定義 ===")
# 1 サンプル 3 家。家 0 は待ち {0}、頭も 0 を 1 位 -> p@1 = 1
#                家 1 は待ち {5}、頭は 5 を 2 位   -> p@1 = 0, p@2 = 0.5
# 家 0 の p@2 は 1/2 = 0.5 (2 枚取って 1 枚当たり)、家 1 も 1/2。よって平均 0.5。
#                家 2 は聴牌なし                    -> 集計から除外される
lg = np.zeros((1, 3, 34), dtype=np.float32)
wt = np.zeros((1, 3, 34), dtype=np.uint8)
lg[0, 0, 0] = 5.0
wt[0, 0, 0] = 1
lg[0, 1, 9] = 5.0
lg[0, 1, 5] = 4.0
wt[0, 1, 5] = 1
tab, npos, nw = hp.precision_table(lg.reshape(1, 102), wt.reshape(1, 102))
check("聴牌している家だけ数える", npos == 2, f"(npos={npos})")
check("p@1 = 0.5", abs(tab[1][0] - 0.5) < 1e-6, f"(={tab[1][0]:.4f})")
check("p@2 = 0.5", abs(tab[2][0] - 0.5) < 1e-6, f"(={tab[2][0]:.4f})")
check("p@1 の上限 = 1.0", abs(tab[1][1] - 1.0) < 1e-6)
check("p@2 の上限 = 0.5 (待ちが 1 枚しかない)", abs(tab[2][1] - 0.5) < 1e-6)

print("=== 3. auc の定義 ===")
lg = np.array([[3.0, 1.0, 2.0, 0.0]], dtype=np.float32)
wt = np.array([[1, 0, 1, 0]], dtype=np.uint8)
check("完全に分離していれば 1.0", abs(hp.auc(lg, wt) - 1.0) < 1e-9, f"(={hp.auc(lg,wt):.4f})")
check("逆順なら 0.0", abs(hp.auc(-lg, wt)) < 1e-9)

print("=== 4. 合成キャッシュを作る ===")
# **学習できる信号を仕込む**。danger を hidden と特徴地図の両方から作れる形にして、
# 学習の輪が動いていれば precision が確実に上がるようにする。
# 乱数だけで作ると「何も学べないから差が出ない」のか
# 「輪が壊れているから差が出ない」のか区別できない (第十一段の桩試験の失敗)。
rng = np.random.default_rng(0)
NT, NV = 12000, 1200
Wmap = rng.normal(size=(256, 3)).astype(np.float32) * 0.3
Whid = rng.normal(size=(1024, 102)).astype(np.float32) * 0.05


def make(n, seed):
    r = np.random.default_rng(seed)
    tmap = r.normal(size=(n, 256, 4, 9)).astype(np.float32) * 0.5
    hid = r.normal(size=(n, 1024)).astype(np.float32) * 0.5
    # 逐牌の寄与 (1x1 conv で拾える) + 大域の寄与 (hidden から)
    per = np.einsum("ncij,ck->nkij", tmap, Wmap).reshape(n, 3, 36)[:, :, :34]
    glob = (hid @ Whid).reshape(n, 3, 34)
    # per と glob を同じ重みにする。こうすると
    #   A (hidden だけ) は glob しか見えない -> 中くらい
    #   B (地図だけ)     は per しか見えない  -> 中くらい
    #   C/D (両方)       -> 高い
    # という切り分けが効くかを確かめられる。
    # 尺度を揃える。揃えないと per の分散が glob の 9 倍あり、
    # A (hidden しか見えない) は原理的に何も当てられず、
    # 「学習の輪が壊れている」のと区別が付かなくなる。
    score = per / per.std() + glob / glob.std()
    # **待ちを score の上位そのものにする**。こうすれば完璧な頭の p@1 は 1.0 で、
    # 偶然 (1.5/34 = 0.044) との差が大きく、学習が動いているかを確実に判定できる。
    # 前の版は上位 6 枚から無作為に選んでいたので天井が 0.25 しかなく、
    # 「学習していない」のか「元々そこまでしか上がらない」のか区別できなかった。
    waits = np.zeros((n, 3, 34), dtype=np.uint8)
    ordr = np.argsort(-score, axis=2)
    for i in range(n):
        for s in range(3):
            if r.random() < 0.45:                       # その家が聴牌しているか
                k = 1 + int(r.random() < 0.5)           # 待ちは 1〜2 枚
                waits[i, s, ordr[i, s, :k]] = 1
    danger = waits.astype(np.float32) * np.where(r.random((n, 3, 1)) < 0.5, 1.0, 0.6)
    return (tmap.astype(np.float16), hid.astype(np.float16),
            danger.reshape(n, 102).astype(np.float16), waits.reshape(n, 102))


os.makedirs("cache_test", exist_ok=True)
for pref, n, sd in (("cache_test/tr", NT, 1), ("cache_test/va", NV, 2)):
    m, h, d, w = make(n, sd)
    np.save(f"{pref}_map.npy", m)
    np.save(f"{pref}_hidden.npy", h)
    np.save(f"{pref}_danger.npy", d)
    np.save(f"{pref}_waits.npy", w)
print(f"  合成 訓練 {NT} / 検証 {NV}")

print("=== 5. 各 variant が形として通るか ===")
dev = torch.device("cpu")
tm = torch.randn(4, 256, 4, 9)
hd = torch.randn(4, 1024)
for nm, cls in (("MLPHead", hp.MLPHead), ("ConvHead", hp.ConvHead),
                ("ConvGlobalHead", hp.ConvGlobalHead), ("BigConvHead", hp.BigConvHead)):
    out = cls()(tm, hd)
    check(f"{nm} -> (4,102)", tuple(out.shape) == (4, 102), f"(={tuple(out.shape)})")

print("=== 6. 学習の輪が本当に学習するか (A/E/B/C/D を 2 epoch) ===")
r = subprocess.run(
    [os.path.abspath(".venv/Scripts/python.exe"), "head_probe.py",
     "--train-cache", "cache_test/tr", "--val-cache", "cache_test/va",
     "--variants", "A,E,B,C,D", "--epochs", "8", "--epochs-big", "24",
     "--batch", "256", "--chunk", "4096"],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
)
print(r.stdout[-2600:])
if r.returncode != 0:
    print("STDERR:", r.stderr[-2000:])
check("head_probe が正常終了する", r.returncode == 0)

import re
vals = dict(re.findall(r"^  ([A-Z]) .{1,40}?\s+(0\.\d{4})", r.stdout, re.M))
print("  読み取った p@1:", vals)
# 合成データでは待ちを score の上位から選んでいるので、
# 学習が動いていれば偶然 (待ち 1.5 枚 / 34 ≒ 0.044) を大きく上回るはず。
# 検定する命題は「学習の輪が回っているか」であって「いくつに届くか」ではない。
# だから閾値は勘で置かず、偶然率と標本数から出す。
# 聴牌している (局面,家) は約 786 組、偶然は 待ち平均/34。
# z = (p@1 - 偶然) / sqrt(偶然(1-偶然)/n) が 4 を超えれば、輪は確実に回っている。
# (A は合成データの都合で glob の半分しか見えないので、絶対値は低くて当然。
#  絶対値に閾値を置くと、その都度こちらの都合で動かすことになる。)
import math as _m
_n, _chance = 786, 1.51 / 34
_se = _m.sqrt(_chance * (1 - _chance) / _n)
print(f"  偶然 {_chance:.4f} / SE {_se:.4f} / 4 SE の線 {_chance + 4*_se:.4f}")
for k in ("A", "E", "B", "C", "D"):
    if k in vals:
        _z = (float(vals[k]) - _chance) / _se
        check(f"{k} が偶然を 4 SE 以上上回る", _z > 4.0, f"(p@1={vals[k]}, z={_z:+.1f})")
check("全 5 変体が表に出ている", all(k in vals for k in "AEBCD"), f"(={sorted(vals)})")
# B は逐牌の寄与しか見られないので、大域も見える C より低いはず (交絡の切り分けが効く)
if "B" in vals and "C" in vals and "A" in vals:
    check("C > B かつ C > A (両方見える頭が片方だけの頭に勝つ = 切り分けが効いている)",
          float(vals["C"]) > float(vals["B"]) and float(vals["C"]) > float(vals["A"]),
          f"(A={vals['A']} B={vals['B']} C={vals['C']})")
if "D" in vals and "C" in vals:
    check("D も C と同程度まで届く (--epochs-big で天井役の欠訓が直る)",
          float(vals["D"]) > float(vals["C"]) * 0.8, f"(C={vals['C']} D={vals['D']})")

print()
print("=== 結果:", "全部通った" if ok else "★ 落ちた項目がある", "===")
sys.exit(0 if ok else 1)
