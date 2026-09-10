"""第二十四段の主判定 —— §53 と本段を逆分散加重で合併する。

【なぜ合併が主で、単独の複製可否が主でないか】
真値が §53 の点推定 -0.00724、SE も同じ約 0.00246 だとすると、
本段が単独で z=2.576 に届く確率は約 63% しかない。
つまり **λ が本当に効いていても、単独の複製失敗はよく起きる**。
それを「効果は無い」と読むのは、功効の足りない検定で結論を出すことで、
第十九段の死区と同類の誤り。合併なら予期される z は約 4.1 で、
はじめて分解能のある問いになる。

【独立性】§53 は種基 500000000、本段は 1.0/1.3/1.6e9。重ならないので
二つの推定は独立とみなせる。分散は加法的に扱う。

【一致性の閂】二つの推定が z>=3 で食い違うなら、合併そのものが
意味を失う。その場合は合併欄を破棄し「未定」と判じる
(予め登録した規則 s24_预登记.md 第四節)。

使い方: python s24_pool.py <λ=0 の CSV 一覧> <λ=10 の CSV 一覧>
"""

from __future__ import annotations

import argparse
import csv
import math

Z99 = 2.5758293

# §53 (第二十三段 確認段) の実測値。種基 500000000、n=108,288。
S53_DIFF = -0.00724
S53_SE = 0.00246


def load(spec):
    d = {}
    for p in [x for x in spec.split(",") if x]:
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                s = int(r["seed"])
                if s in d:
                    raise SystemExit(f"★ 種 {s} が重複 ({p})")
                d[s] = int(r["rank"])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="λ=0 側のカンマ区切り CSV 一覧")
    ap.add_argument("var", help="λ=10 側のカンマ区切り CSV 一覧")
    cli = ap.parse_args()

    a, b = load(cli.base), load(cli.var)
    if set(a) != set(b):
        raise SystemExit(f"★ 種の集合が違う ({len(a)} 対 {len(b)})")
    ks = sorted(a)
    dr = [b[k] - a[k] for k in ks]
    n = len(dr)
    m = sum(dr) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in dr) / (n - 1))
    se = sd / math.sqrt(n)

    print(f"本段 (種基 1.0/1.3/1.6e9)  n={n:,}  差 {m:+.5f} ± {se:.5f}  z={m / se:+.2f}")
    print(f"  99% 区間 [{m - Z99 * se:+.5f}, {m + Z99 * se:+.5f}]  (描述。判据ではない)")
    print(f"§53 (種基 5e8)            n=108,288  差 {S53_DIFF:+.5f} ± {S53_SE:.5f} "
          f" z={S53_DIFF / S53_SE:+.2f}")

    # 一致性の閂を先に通す
    dd = m - S53_DIFF
    dse = math.sqrt(se ** 2 + S53_SE ** 2)
    zc = dd / dse
    print()
    print(f"一致性: 本段 - §53 = {dd:+.5f} ± {dse:.5f}  z={zc:+.2f}")
    if abs(zc) >= 3.0:
        print("★ 二つの推定が z>=3 で食い違う。**合併は破棄**。")
        print("   予め登録した規則により「未定」-> λ=0 に戻す。")
        return

    # 逆分散加重
    wa, wb = 1.0 / se ** 2, 1.0 / S53_SE ** 2
    pm = (m * wa + S53_DIFF * wb) / (wa + wb)
    pse = math.sqrt(1.0 / (wa + wb))
    lo, hi = pm - Z99 * pse, pm + Z99 * pse
    print()
    print("===== 合併 (逆分散加重。予め登録した主たる出力) =====")
    print(f"  差 {pm:+.5f} ± {pse:.5f}   z={pm / pse:+.2f}")
    print(f"  **99% 区間 [{lo:+.5f}, {hi:+.5f}]**")

    print()
    if hi < 0:
        print("  方向 : λ=10 が強い (上端 < 0) -> §53 の採用を **維持**")
    elif lo > 0:
        print("  方向 : λ=10 が弱い (下端 > 0) -> 採用を撤回。§53 は偽陽性")
    else:
        print("  方向 : 未定 (区間が 0 を跨ぐ) -> 採用を撤回し λ=0 に戻す (既定)")
    if lo > -0.02 and hi < 0.02:
        print("  大きさ: 区間は ±0.02 の内側 -> §26 の -0.0331 より小さい")
    else:
        print("  大きさ: |値| >= 0.02 を含む -> §26 量級を排除できない")


if __name__ == "__main__":
    main()
