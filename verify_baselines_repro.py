"""今の batched_eval.py が、改修前に走らせた基線の腕を逐行で再現するか。

【なぜ要るか 2026-09-12】第二十五・二十六段は、既にある腕を基線に使って
新しい腕だけを走らせる (費用を半分にするため)。
  s23c_lam10_*   v4 λ=10、種基 5e8        (第二十五段 確認の基線)
  s24_lam10_*    v4 λ=10、種基 1.0e9 ...  (第二十五段 複製 / 第二十六段 の基線)
  s21_r?_a_*     v4 λ=0、 種基 1.0e9 ...  (第二十六段 の基線)
これらは **今日 batched_eval.py に旗を足す前** に走ったもの。
新しい腕は改修後のコードで走る。もし改修が既定の経路を僅かでも変えていれば、
対にした二腕は別々の物差しで測ったことになり、差は旗の効果ではなくなる。

各基線から 320 半荘 (slot 0..31、idx 0..9) を今のコードで走らせ直し、
**逐行一致** を要求する。

【検出力】同じ種 (1.0e9) で λ=0 と λ=10 を走らせているので、
その二つが食い違うことを確かめる。一致してしまうなら λ が効いていない。

印 baselines_repro_verified.txt は全部通ってから最後に書く。
"""

from __future__ import annotations

import os
import subprocess
import sys

from paired_stats import load_ranks

MARK = "baselines_repro_verified.txt"
N_SLOTS = 32
PER = 10
CASES = [
    # (名前, 種基, λ, 既存の基線断片 (slot 0..31 を含むもの))
    ("s23c_lam10", 500000000, 10.0, "s23c_lam10_p0_c0.csv"),
    ("s24_lam10", 1000000000, 10.0, "s24_lam10_r1_p0_c0.csv"),
    ("s21_a_lam0", 1000000000, 0.0, "s21_r1_a_p0.csv"),
]


def run(name, base, lam, out):
    cmd = [sys.executable, "batched_eval.py",
           "--ckpt-a", "sl_baseline_frozen_v4.pth",
           "--hanchan", str(N_SLOTS * PER), "--slots", str(N_SLOTS),
           "--slot-offset", "0", "--idx-offset", "0",
           "--eval-seed", str(base), "--device", "dml",
           "--danger-lambda", str(lam), "--dump", out]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"  [{name}] 種基 {base} λ={lam}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"★ {name} が落ちた")


def load_full(path):
    """{種: (順位, 収支)}。収支まで比べる (検出力は収支のほうが高い)。"""
    import csv
    with open(path, encoding="utf-8") as fh:
        return {int(r["seed"]): (int(r["rank"]), int(float(r["net"])))
                for r in csv.DictReader(fh)}


def main():
    if os.path.exists(MARK):
        os.remove(MARK)
    os.makedirs("verify_knobs", exist_ok=True)
    got = {}
    bad_total = 0
    for name, base, lam, ref_path in CASES:
        if not os.path.exists(ref_path):
            raise SystemExit(f"★ 基線 {ref_path} が無い")
        out = os.path.join("verify_knobs", f"repro_{name}.csv")
        run(name, base, lam, out)
        g = load_full(out)
        ref = load_full(ref_path)
        miss = [s for s in g if s not in ref]
        if miss:
            raise SystemExit(f"★ {name}: 生成した種 {len(miss)} 個が基線に無い。種の式がずれている")
        bad = [s for s in g if g[s] != ref[s]]
        print(f"  {name}: 一致 {len(g) - len(bad)}/{len(g)}")
        for s in bad[:5]:
            print(f"    種 {s}  基線 {ref[s]}  今 {g[s]}")
        bad_total += len(bad)
        got[name] = g

    # 検出力: 同じ種で λ=0 と λ=10 が食い違うこと
    a, b = got["s21_a_lam0"], got["s24_lam10"]
    n_diff = sum(1 for s in a if a[s] != b[s])
    print(f"  検出力: 同じ種で λ=0 と λ=10 の食い違い {n_diff}/{len(a)}")
    if n_diff == 0:
        raise SystemExit("★ λ=0 と λ=10 が全く同じ。λ が効いていないか、比べ方に検出力が無い")
    if bad_total:
        raise SystemExit(f"★ 基線と {bad_total} 行食い違った。改修後のコードは別の物差し。"
                         "基線を再利用してはいけない")
    with open(MARK, "w", encoding="utf-8") as fh:
        fh.write(f"baselines reproduced: {', '.join(c[0] for c in CASES)} "
                 f"({N_SLOTS * PER} 半荘ずつ、逐行一致)\n")
    print(f"=== 全部一致。印 {MARK} ===")


if __name__ == "__main__":
    main()
