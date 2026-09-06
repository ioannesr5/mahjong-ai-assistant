"""同じ牌山の上で 2 つのチェックポイントの順位を突き合わせ、対応のある検定を行う。

【なぜ対応が要るか】順位の標準偏差は 1 半荘あたり約 1.118 で、
0.03 の差を独立標本で見ようとすると 2 万半荘を超える。同じ種
(= 同じ牌山) を両方に食わせて差を取れば配牌の運が相殺され、
SD(差) は約 1.10 まで落ちる (第十四段の実測)。

【この道具が守っていること】
1. 種の集合が食い違ったら **黙って内部結合せずに落ちる**。
   --eval-only-hanchan と --eval-workers が両者で違うと種の集合が
   ずれる (種 = base + worker_id*1e6 + idx)。内部結合すると
   行数が減るだけで結果は出てしまい、対応の無い比較に静かに退化する。
2. 種の重複を拒む。重複があると結合が行を増やして SE を過小評価する。
3. 「2.50 が互角」を基準にしない。0 席は座次が固定なので、
   同一モデル同士でも 2.50 ちょうどにはならない。基準は必ず基線側の実測。
"""

from __future__ import annotations

import argparse
import csv
import math


def load(spec):
    """seed -> (rank, net) を返す。spec はカンマ区切りで複数の CSV を取れる。

    複数を渡すのは、評価を何回かに分けて回したものを合算するため。
    重複した種があれば落ちる —— 同じ牌山を 2 回数えると独立な標本が
    増えたように見えて SE を過小評価する。
    """
    out = {}
    paths = [p for p in spec.split(",") if p]
    if not paths:
        raise SystemExit("★ CSV が指定されていない")
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sd = row["seed"]
                if sd in out:
                    raise SystemExit(f"★ {path}: 種 {sd} が重複している。"
                                     "結合が行を増やして SE を過小評価する")
                out[sd] = (float(row["rank"]), float(row["net"]))
    if not out:
        raise SystemExit(f"★ {spec}: 行が無い")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="基線の CSV (v3 が 0 席)。カンマ区切りで複数可")
    ap.add_argument("var", help="変体の CSV (v4 が 0 席)。カンマ区切りで複数可")
    ap.add_argument("--label-base", default="base")
    ap.add_argument("--label-var", default="var")
    args = ap.parse_args()

    b, v = load(args.base), load(args.var)
    kb, kv = set(b), set(v)
    if kb != kv:
        raise SystemExit(
            f"★ 種の集合が違う。対応のある比較ができない。"
            + chr(10) + f"  {args.base}: {len(kb)} 個 / {args.var}: {len(kv)} 個"
            + chr(10) + f"  共通 {len(kb & kv)} 個 / 基線のみ {len(kb - kv)} 個"
            f" / 変体のみ {len(kv - kb)} 個"
            + chr(10) + "  --eval-only-hanchan と --eval-workers を両者で"
            "揃えたか確認すること (種 = base + worker_id*1e6 + idx)")

    seeds = sorted(kb)
    n = len(seeds)
    dr = [v[s][0] - b[s][0] for s in seeds]
    dn = [v[s][1] - b[s][1] for s in seeds]

    def stats(d):
        m = sum(d) / n
        if n < 2:
            return m, float("nan"), float("nan"), float("nan")
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
        se = sd / math.sqrt(n)
        return m, sd, se, (m / se if se > 0 else float("nan"))

    mr_b = sum(b[s][0] for s in seeds) / n
    mr_v = sum(v[s][0] for s in seeds) / n
    mn_b = sum(b[s][1] for s in seeds) / n
    mn_v = sum(v[s][1] for s in seeds) / n

    dm, dsd, dse, z = stats(dr)
    nm, nsd, nse, nz = stats(dn)

    print(f"対応のある比較  n = {n:,} 半荘 (同一の牌山)")
    print()
    print(f"  平均順位  {args.label_base} {mr_b:.4f}  ->  {args.label_var} {mr_v:.4f}")
    print(f"    差 {dm:+.4f} ± {dse:.4f}   SD(差) {dsd:.4f}   z = {z:+.2f}")
    print(f"    (順位は小さいほど強い。差が負なら {args.label_var} が強い)")
    print()
    print(f"  平均収支  {args.label_base} {mn_b:+.1f}  ->  {args.label_var} {mn_v:+.1f}")
    print(f"    差 {nm:+.1f} ± {nse:.1f}   z = {nz:+.2f}")
    print()
    # 効いた向きではなく、この n で見える大きさを先に言う。
    print(f"  この n で z=3 に届く順位差の大きさ: {3 * dse:.4f}")
    print("  ※ 基準は 2.50 ではなく基線側の実測値。0 席は座次が固定なので"
          "同一モデル同士でも 2.50 にはならない。")


if __name__ == "__main__":
    main()
