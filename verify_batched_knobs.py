"""batched_eval.py の旗 (λ / 立直 bias / oracle) が旧経路と逐行同じ結果を出すか。

【なぜ要るか 2026-09-12】第二十段の突き合わせ (verify_batched_eval.py) は
**旗を何も立てない** 状態だけを比べた。その後の第二十三・二十四段は
batched 経路で λ=10 を回し、§53 は「v3 で -0.0331 だったものが v4 で 22%」と
**旧経路の数と batched 経路の数を跨いで** 比べている。
λ>0 の batched 経路が旧経路と同じ方策かどうかは、一度も確かめていなかった。

今回は第二十五段 (立直 bias) と第二十六段 (oracle 天井) のために旗を足したので、
それと一緒に λ も確かめる。

【比べる構成】すべて v4 を 0 席、v3 を 1-3 席:
  K0  旗なし                     旧経路の既存 CSV (eval_r1_v4.csv) と比べる
  K1  λ=10 + 立直 bias +2         旧経路をここで走らせて参照を作る
  K2  oracle λ=4 (予測 λ=0)       同上
batched 側は CPU と DirectML の両方。原因を切り分けるため (第二十段と同じ理由)。

【検出力を先に見る】「常に一致と言う空の検査」にしないため、
  K1 と K0、K2 と K0、それに λ=10 だけと λ=10+立直 +2 が
  同じ種で **食い違う** ことを先に確かめる。立直 bias が黙って無視されていれば
  最後の組が全一致になって、ここで落ちる。

【印】batched_knobs_verified.txt は全部通ってから最後に書く。
走り始めに消す (前回の印が残って「通った」と読まれないように)。

usage: python verify_batched_knobs.py
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys

MARK = "batched_knobs_verified.txt"
CKPT = "sl_baseline_frozen_v4.pth"
OUT_DIR = "verify_knobs"

# 旧経路の既存参照 (第十九段 第 1 回、v4、旗なし)
K0_REF = "eval_r1_v4.csv"
K0_SEED = 20260907
# 新しく作る参照の種。結論に使うどの種域とも重ならない
NEW_SEED = 950000000

WORKERS = 12          # 旧経路の worker 数 = batched の slot 数
HANCHAN = 240         # 1 worker / slot あたり 20

CONFIGS = {
    "K1": {"danger": 10.0, "riichi": 2.0, "oracle": 0.0},
    "K2": {"danger": 0.0, "riichi": 0.0, "oracle": 4.0},
}


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return {int(r["seed"]): (int(r["rank"]), int(float(r["net"])))
                for r in csv.DictReader(fh)}


def _run(cmd, tag):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print(f"  [{tag}] $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if r.returncode != 0:
        print(r.stdout[-2500:])
        print(r.stderr[-2500:])
        raise SystemExit(f"★ {tag} が終了コード {r.returncode} で落ちた")
    for line in r.stdout.splitlines():
        if "半荘/秒" in line or "結果" in line:
            print(f"    {line.strip()}")


def run_old(tag, cfg, seed, out):
    cmd = [sys.executable, "rl_ppo_trainer.py", "--eval-only", CKPT,
           "--eval-only-hanchan", str(HANCHAN), "--eval-workers", str(WORKERS),
           "--eval-seed", str(seed), "--eval-dump", out,
           "--danger-lambda", str(cfg["danger"]),
           "--riichi-bias", str(cfg["riichi"]),
           "--oracle-danger-lambda", str(cfg["oracle"])]
    _run(cmd, f"旧経路 {tag}")
    return load(out)


def run_batched(tag, cfg, seed, device, out):
    cmd = [sys.executable, "batched_eval.py", "--ckpt-a", CKPT,
           "--hanchan", str(HANCHAN), "--slots", str(WORKERS),
           "--eval-seed", str(seed), "--device", device, "--dump", out,
           "--danger-lambda", str(cfg["danger"]),
           "--riichi-bias", str(cfg["riichi"]),
           "--oracle-danger-lambda", str(cfg["oracle"])]
    _run(cmd, f"batched {tag} {device}")
    return load(out)


def compare(name, got, ref):
    common = sorted(set(got) & set(ref))
    if len(common) != len(got):
        raise SystemExit(f"★ {name}: 生成 {len(got)} 行のうち {len(common)} 行しか"
                         "参照に無い。種の式か slot 数がずれている")
    bad = [s for s in common if got[s] != ref[s]]
    print(f"  {name}: 一致 {len(common) - len(bad)}/{len(common)}")
    for s in bad[:5]:
        print(f"    種 {s}  参照 {ref[s]}  batched {got[s]}")
    return len(bad)


def differ(name, a, b):
    """検出力: 同じ種で違う結果が出ることを確かめる。"""
    common = sorted(set(a) & set(b))
    if len(common) != len(a) or len(common) != len(b):
        raise SystemExit(f"★ {name}: 種の集合が違う ({len(a)} / {len(b)})")
    n = sum(1 for s in common if a[s] != b[s])
    print(f"  {name}: 食い違い {n}/{len(common)}")
    if n == 0:
        raise SystemExit(f"★ {name}: 1 行も食い違わない。旗が効いていないか、"
                         "比べ方に検出力が無い")
    return n


def main():
    if os.path.exists(MARK):
        os.remove(MARK)
    for f in (CKPT, "sl_baseline_frozen.pth", K0_REF, "batched_eval.py",
              "rl_ppo_trainer.py"):
        if not os.path.exists(f):
            raise SystemExit(f"★ {f} が無い")
    os.makedirs(OUT_DIR, exist_ok=True)
    p = lambda name: os.path.join(OUT_DIR, name)
    nobias = {"danger": 0.0, "riichi": 0.0, "oracle": 0.0}
    lam_only = {"danger": 10.0, "riichi": 0.0, "oracle": 0.0}
    devices = ("cpu", "dml")

    print("=== 1. 検出力 (batched, DirectML, 新しい種) ===")
    b0 = run_batched("K0", nobias, NEW_SEED, "dml", p("pw_k0.csv"))
    bl = run_batched("λ10のみ", lam_only, NEW_SEED, "dml", p("pw_lam.csv"))
    b1 = run_batched("K1", CONFIGS["K1"], NEW_SEED, "dml", p("pw_k1.csv"))
    b2 = run_batched("K2", CONFIGS["K2"], NEW_SEED, "dml", p("pw_k2.csv"))
    differ("K1 対 K0", b1, b0)
    differ("立直 +2 の有無 (λ=10 どうし)", b1, bl)
    differ("K2 対 K0", b2, b0)

    total_bad = 0
    print()
    print("=== 2. K0 旗なし: batched 対 旧経路の既存参照 ===")
    ref0 = load(K0_REF)
    for dev in devices:
        got = run_batched("K0", nobias, K0_SEED, dev, p(f"k0_{dev}.csv"))
        total_bad += compare(f"K0 {dev}", got, ref0)

    for tag, cfg in CONFIGS.items():
        print()
        print(f"=== 3. {tag} {cfg}: batched 対 旧経路 (ここで参照を作る) ===")
        ref = run_old(tag, cfg, NEW_SEED, p(f"old_{tag}.csv"))
        if len(ref) != HANCHAN:
            raise SystemExit(f"★ 旧経路 {tag} が {len(ref)} 行 (期待 {HANCHAN})")
        for dev in devices:
            got = run_batched(tag, cfg, NEW_SEED, dev, p(f"{tag}_{dev}.csv"))
            total_bad += compare(f"{tag} {dev}", got, ref)

    print()
    if total_bad:
        raise SystemExit(f"★ 食い違い合計 {total_bad} 行。この旗の batched 経路は"
                         "旧経路と別の物差し。使ってはいけない")
    with open(MARK, "w", encoding="utf-8") as fh:
        fh.write(f"knobs verified K0/K1/K2 x cpu,dml n={HANCHAN} "
                 f"seed={NEW_SEED} (K0 は {K0_SEED})\n")
    print(f"=== 全部一致。印 {MARK} を書いた ===")


if __name__ == "__main__":
    main()
