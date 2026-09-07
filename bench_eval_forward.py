"""評価の前向きが、どの装置・どの batch でどれだけ出るかを測る。

【なぜ要るか 2026-09-07】第十九段で「測ることの値段」が判った:
z=3 で言い切るのに、効果が -0.024 なら 25 時間、-0.012 なら 102 時間、
-0.006 なら 407 時間。**今後の問いはすべて評価の処理能力で頭を打つ。**

ところが評価は torch.device("cpu") で、しかも **1 手ずつ batch=1** の
前向きを回している。その間 GPU (RX 9070 XT) は丸ごと遊んでいる。

【何を分けて測るか】速くなる余地は 2 つあり、混ぜて測ると判断を誤る:
  1. **batch にまとめること** —— 12 の対局を歩調を合わせて進め、
     前向きを 1 回にまとめる。CPU のままでも効く可能性がある。
  2. **GPU に載せること** —— DirectML。
1 だけで足りるなら 2 は要らない。だから CPU の batch=1 / batch=N と
DML の batch=N を全部測って、どちらの寄与かを分離する。

【Amdahl】前向きが評価時間の何割かを別に測らないと、この数字は
上界にしかならない。それは bench_eval_share.py で測る。
ここで出るのは「前向きだけを見たときの天井」。
"""

from __future__ import annotations

import argparse
import time

import torch

from models import SmartMahjongMultiTaskNet
from rl_ppo_trainer import PolicyInferenceWrapper, infer_net_config, load_policy_state


def make_inputs(n, device):
    return (torch.zeros(n, 256, 4, 9, device=device),
            torch.zeros(n, 16, device=device),
            torch.zeros(n, 72, dtype=torch.int64, device=device))


def bench(model, device, batch, min_seconds=3.0, warmup=5, sync=None):
    """1 秒あたり何局面ぶんの前向きが出るかを返す。

    【計測時間を固定する 2026-09-07】反復回数を固定すると、速い設定ほど
    計測時間が短くなって雑音に埋もれる。最初の試行で 1 回の所要を掴み、
    min_seconds に届く回数まで回す。DirectML の最初の実測は
    batch 16 が 2820、batch 32 が 928 と **非単調** で、
    どれも 0.1 秒しか回していなかった。
    """
    x = make_inputs(batch, device)
    with torch.no_grad():
        for _ in range(warmup):
            out = model(*x)
        if sync:
            sync(out)
        # 1 回の所要を粗く測って反復回数を決める
        t0 = time.perf_counter()
        out = model(*x)
        if sync:
            sync(out)
        per = max(time.perf_counter() - t0, 1e-6)
        iters = max(3, int(min_seconds / per))

        t0 = time.perf_counter()
        for _ in range(iters):
            out = model(*x)
        # 【非同期に注意】DirectML は投げっぱなしになりうるので、
        # 結果を CPU に引くまで待たないと「無限に速い」が出る。
        if sync:
            sync(out)
        dt = time.perf_counter() - t0
    return batch * iters / dt, dt, iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sl_baseline_frozen.pth")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--batches", default="1,8,16,32,64,128")
    args = ap.parse_args()

    sd = load_policy_state(args.ckpt)[1]
    cfg = infer_net_config(sd)
    print(f"重み {args.ckpt}  構成 {cfg}")

    batches = [int(b) for b in args.batches.split(",")]

    def build(device):
        m = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **cfg).to(device)
        m.load_state_dict(sd)
        m.eval()
        # 評価と同じ経路を測る。素の forward ではなく wrapper。
        return PolicyInferenceWrapper(m)

    results = {}
    ncpu = torch.get_num_threads()

    # 【1 worker と同じ条件で測る】現行の評価は worker ごとに
    # OMP_NUM_THREADS=1 で、それを 12 本並べている。全コアを使った
    # batch=1 の数字と比べると苹果对橘子になる。
    print()
    print(f"=== CPU 1 スレッド (現行の worker 1 本と同条件) ===")
    torch.set_num_threads(1)
    cpu1 = build(torch.device("cpu"))
    rate1, dt1, it1 = bench(cpu1, torch.device("cpu"), 1)
    base = rate1
    print(f"  batch    1   {rate1:>9.1f} 局面/秒   ({dt1:.2f}s / {it1} 回)")
    print(f"  -> 12 本ぶんの合計 {rate1 * 12:>9.1f} 局面/秒 (これが現行の実力)")
    agg_now = rate1 * 12

    print()
    print(f"=== CPU 全 {ncpu} スレッド ===")
    torch.set_num_threads(ncpu)
    cpu = build(torch.device("cpu"))
    for b in batches:
        rate, dt, it = bench(cpu, torch.device("cpu"), b)
        results[("cpu", b)] = rate
        print(f"  batch {b:>4}   {rate:>9.1f} 局面/秒   ({dt:.2f}s / {it} 回)   "
              f"現行合計 比 {rate/agg_now:>5.2f}x")

    print()
    print("=== DirectML (RX 9070 XT) ===")
    try:
        import torch_directml
        dev = torch_directml.device()

        def sync(out):
            # 出力を CPU に引いて完了を待つ
            (out[0] if isinstance(out, (tuple, list)) else out).cpu()

        dml = build(dev)
        for b in batches:
            try:
                rate, dt, it = bench(dml, dev, b, sync=sync)
                results[("dml", b)] = rate
                print(f"  batch {b:>4}   {rate:>9.1f} 局面/秒   ({dt:.2f}s / {it} 回)   "
                      f"現行合計 比 {rate/agg_now:>5.2f}x")
            except Exception as exc:
                print(f"  batch {b:>4}   × {type(exc).__name__}: {str(exc)[:70]}")
    except Exception as exc:
        print(f"  DirectML が使えない: {type(exc).__name__}: {exc}")

    print()
    print("=== まとめ (前向きだけを見たときの天井) ===")
    best_cpu = max((r for (d, b), r in results.items() if d == "cpu"), default=0)
    best_dml = max((r for (d, b), r in results.items() if d == "dml"), default=0)
    print(f"  現行 (CPU 1 スレッド batch=1) x 12 本  {agg_now:>9.1f} 局面/秒   1.00x")
    print(f"  CPU 全スレッドで batch にまとめる      {best_cpu:>9.1f} 局面/秒  {best_cpu/agg_now:>5.2f}x")
    if best_dml:
        print(f"  DirectML で batch にまとめる           {best_dml:>9.1f} 局面/秒  {best_dml/agg_now:>5.2f}x")
    print()
    print("  ※ これは前向きだけの天井。評価の実時間には環境の駒進めや")
    print("     特徴量の組み立ても入るので、実際の短縮率はこれより小さい。")
    print("     その割合は bench_eval_share.py で別に測る。")


if __name__ == "__main__":
    main()
