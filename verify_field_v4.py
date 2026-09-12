"""対戦相手を v4 に替えた batched 経路の物差しを確かめる (第二十七段の閂)。

【なぜ旧経路と突き合わせないか】rl_ppo_trainer.py の --eval-only は
対戦相手を sl_baseline_frozen.pth (v3) に **決め打ち** している。
v4 を相手にした旧経路の参照は原理的に作れない。

【代わりに確かめること】
  1. CPU と DirectML が逐行一致する (装置による分岐が無い)
     第二十段で「v4 を 0 席」の前向きは CPU/DML 一致を確かめたが、
     「v4 を 1-3 席の batch 群」に置いたことは一度も無い。
  2. 検出力: 同じ種・同じ 0 席構成で、相手を v3 -> v4 に替えると
     結果が食い違う。食い違わなければ --ckpt-b が効いていない。
  3. 0 席も相手も素の v4 (自己対局) の平均順位が 2.5 から大きく外れない。
     240 半荘なので SE は約 0.07。|平均 - 2.5| が 0.3 を超えたら
     座席の扱いか相手の組み立てが壊れていると見る (約 4 SE)。

0 席は第二十七段で使う「整套配置」(λ=10 + 立直 +2) にして、旗の経路も一緒に通す。
印 field_v4_verified.txt は全部通ってから最後に書く。
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys

MARK = "field_v4_verified.txt"
V4 = "sl_baseline_frozen_v4.pth"
V3 = "sl_baseline_frozen.pth"
SEED = 970000000        # 結論に使うどの種域とも重ならない
SLOTS = 12
HANCHAN = 240
OUT = "verify_knobs"


def run(tag, ckpt_b, device, knobs):
    out = os.path.join(OUT, f"field_{tag}.csv")
    cmd = [sys.executable, "batched_eval.py", "--ckpt-a", V4, "--ckpt-b", ckpt_b,
           "--hanchan", str(HANCHAN), "--slots", str(SLOTS),
           "--eval-seed", str(SEED), "--device", device, "--dump", out]
    if knobs:
        cmd += ["--danger-lambda", "10", "--riichi-bias=2"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"  [{tag}] 相手 {ckpt_b} / {device} / {'整套' if knobs else '素'}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"★ {tag} が落ちた")
    with open(out, encoding="utf-8") as fh:
        return {int(x["seed"]): (int(x["rank"]), int(float(x["net"])))
                for x in csv.DictReader(fh)}


def main():
    if os.path.exists(MARK):
        os.remove(MARK)
    for f in (V4, V3, "batched_eval.py"):
        if not os.path.exists(f):
            raise SystemExit(f"★ {f} が無い")
    os.makedirs(OUT, exist_ok=True)

    print("=== 1. CPU 対 DirectML (相手 v4、0 席は整套) ===")
    c = run("pkg_v4_cpu", V4, "cpu", True)
    d = run("pkg_v4_dml", V4, "dml", True)
    if set(c) != set(d) or len(c) != HANCHAN:
        raise SystemExit(f"★ 種の集合が違う ({len(c)} / {len(d)})")
    bad = [s for s in c if c[s] != d[s]]
    print(f"  一致 {HANCHAN - len(bad)}/{HANCHAN}")
    for s in bad[:5]:
        print(f"    種 {s}  cpu {c[s]}  dml {d[s]}")

    print("=== 2. 検出力: 相手を v3 に替えると食い違うか ===")
    e = run("pkg_v3_dml", V3, "dml", True)
    n_diff = sum(1 for s in d if d[s] != e[s])
    print(f"  相手 v4 対 v3 の食い違い {n_diff}/{HANCHAN}")

    print("=== 3. 自己対局 (0 席も相手も素の v4) の平均順位 ===")
    p = run("plain_v4_dml", V4, "dml", False)
    m = sum(v[0] for v in p.values()) / len(p)
    print(f"  平均順位 {m:.4f}  (2.5 からの乖離 {m - 2.5:+.4f}、閾値 ±0.3)")

    if bad:
        raise SystemExit(f"★ CPU と DirectML が {len(bad)} 行食い違う。装置で分岐している")
    if n_diff == 0:
        raise SystemExit("★ 相手を替えても 1 行も変わらない。--ckpt-b が効いていない")
    if abs(m - 2.5) > 0.3:
        raise SystemExit("★ 自己対局の平均順位が 2.5 から大きく外れる。座席か相手の組み立てを疑う")
    with open(MARK, "w", encoding="utf-8") as fh:
        fh.write(f"field v4 verified: cpu=dml {HANCHAN}/{HANCHAN}, "
                 f"相手替えで {n_diff} 行変化, 自己対局 {m:.4f}\n")
    print(f"=== 全部通った。印 {MARK} ===")


if __name__ == "__main__":
    main()
