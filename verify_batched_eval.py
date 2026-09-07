"""batched_eval.py が現行の物差しと **逐行同じ結果** を出すことを確かめる。

【なぜ要るか 2026-09-07】評価を GPU に載せて約 10 倍にしたい。だが評価経路には
15,012 半荘の履歴が乗っている。装置が変われば浮動小数が僅かに変わり、
僅差の argmax が反転して牌の流れごと分岐しうる。そうなると
**対の比較は成立しても、過去の数字との地続き性が切れる**。

貪欲かつ牌山固定なので、正しければ **逐行一致するはず**。
一致しないなら「速いが別の物差し」であって、それは別の話になる。

【二段構えにする理由】分岐の原因を切り分けるため:
  1. CPU の batch 版 対 物差し  -> batch にまとめること自体が原因か
  2. DirectML     対 物差し    -> 装置が原因か
1 が一致して 2 が食い違えば、原因は装置だと確定する。

【検出力】この比べ方が本当に違いを検出できることを先に確かめる
(CLAUDE.md 第三条)。v3 と v4 を同じ種で比べて食い違いが出ることを見る。
それをしないと「常に一致と言う空の検査」を書いてしまう。

【なぜ収支まで見るか】順位は 4 通りしかないので、手が変わっても偶然
同じ順位になることがある。収支は素点なので、一手でも違えば
ほぼ確実に違う値になる。**検出力は収支のほうが高い。**

usage:
  python verify_batched_eval.py --ref eval_r1_v3.csv --hanchan 240
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["seed"]: (int(r["rank"]), int(float(r["net"])))
                for r in csv.DictReader(fh)}


def run_batched(ckpt, hanchan, slots, seed, device, out):
    cmd = [sys.executable, "batched_eval.py",
           "--ckpt-a", ckpt, "--hanchan", str(hanchan), "--slots", str(slots),
           "--eval-seed", str(seed), "--device", device, "--dump", out]
    print(f"  $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"★ batched_eval.py が終了コード {r.returncode} で落ちた")
    for line in r.stdout.splitlines():
        if "半荘/秒" in line:
            print(f"    {line.strip()}")
    return load(out)


def compare(name, got, ref):
    common = sorted(set(got) & set(ref), key=int)
    if not common:
        raise SystemExit(f"★ {name}: 共通の種が無い。slots と種が物差しと違う")
    if len(common) != len(got):
        raise SystemExit(f"★ {name}: 生成した {len(got)} 行のうち "
                         f"{len(common)} 行しか物差しに無い。種の式がずれている")
    bad = [s for s in common if got[s] != ref[s]]
    print(f"  {name}: 一致 {len(common) - len(bad)}/{len(common)}")
    for s in bad[:5]:
        print(f"    種 {s}  物差し {ref[s]}  新 {got[s]}")
    return len(bad), len(common)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="eval_r1_v3.csv",
                    help="現行経路が出した物差しの CSV")
    ap.add_argument("--ref-seed", type=int, default=20260907)
    ap.add_argument("--ref-slots", type=int, default=12,
                    help="物差しを作ったときの worker 数。種の式に入るので揃える")
    ap.add_argument("--hanchan", type=int, default=240)
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--power-ref", default="eval_r1_v4.csv",
                    help="検出力の確認用。物差しと違うはずの CSV")
    ap.add_argument("--devices", default="cpu,dml")
    args = ap.parse_args()

    ref = load(args.ref)
    print(f"物差し {args.ref}  {len(ref):,} 行")

    # --- 0. この比べ方に検出力があるか --------------------------------------
    # これが無いと「常に一致」と言うだけの空の検査になる。
    try:
        other = load(args.power_ref)
        c = sorted(set(ref) & set(other), key=int)[:args.hanchan]
        nbad = sum(1 for s in c if ref[s] != other[s])
        print(f"検出力: {args.ref} 対 {args.power_ref} の {len(c)} 種で "
              f"食い違い {nbad}")
        if nbad == 0:
            raise SystemExit("★ 違うはずの 2 つが全一致した。この比べ方に検出力が無い")
    except FileNotFoundError:
        raise SystemExit(f"★ 検出力の確認用 {args.power_ref} が無い。"
                         "空の検査を書かないために必須")

    # --- 1/2. 装置ごとに突き合わせる ----------------------------------------
    fail = 0
    for dev in args.devices.split(","):
        dev = dev.strip()
        if not dev:
            continue
        print()
        print(f"=== {dev} ===")
        out = f"verify_batched_{dev}.csv"
        got = run_batched(args.ckpt, args.hanchan, args.ref_slots,
                          args.ref_seed, dev, out)
        nbad, n = compare(f"{dev} 対 物差し", got, ref)
        if nbad:
            fail = 1

    print()
    if fail:
        print("★ 食い違いがある。速いが **別の物差し** になっている。")
        print("  対の比較自体は両腕とも同じ装置なら成立するが、")
        print("  15,012 半荘の履歴とは地続きでなくなる。採用の前に判断が要る。")
    else:
        print("合格: batched_eval.py は現行の物差しと逐行同じ結果を出す")
    return fail


if __name__ == "__main__":
    raise SystemExit(main())
