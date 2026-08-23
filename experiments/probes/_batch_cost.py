"""バッチ推論のスループットを測る。展開探索が成り立つかはこの一点で決まる。

実測済み: バッチ 1 の CPU 推論は 26.69 ms/回 = エンジン 550 手ぶん。
これでは 1 決定あたり K=5 でも 112 秒かかり、探索は成立しない。

しかし rollout worker は中央バッチ推論で実測 800 手/秒 を出している。
候補 14 手 x K 回の展開を「同時刻の局面」でまとめて 1 バッチにすれば、
同じ桁数の改善が期待できる。それを確かめる。

CPU と DirectML の両方で測る。探索は評価と同じく多プロセスで回すので、
1 プロセスあたりのスレッドを絞った状態 (OMP=1) も見る。
"""


from __future__ import annotations

# experiments/probes/ から実行しても親のモジュール (models, mahjong_env ...) を
# 読めるようにする。python は「スクリプトのあるディレクトリ」を sys.path に入れる
# ので、リポジトリ直下を明示的に足す必要がある。
import pathlib as _pl
import sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402

from models import SmartMahjongMultiTaskNet  # noqa: E402


def bench(device_name, sizes, threads=1):
    torch.set_num_threads(threads)
    try:
        if device_name == "dml":
            import torch_directml
            device = torch_directml.device()
        else:
            device = torch.device("cpu")
        net = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(device)
        net.eval()
    except Exception as e:
        print(f"  {device_name}: 利用不可 ({type(e).__name__}: {str(e)[:60]})")
        return {}

    out = {}
    for B in sizes:
        s2d = torch.zeros(B, 256, 4, 9, device=device)
        cv = torch.zeros(B, 16, device=device)
        sq = torch.zeros(B, 72, dtype=torch.int64, device=device)
        with torch.no_grad():
            for _ in range(2):
                net(s2d, cv, sq, rl_mode=True)
            reps = 10 if B <= 256 else 5
            t0 = time.perf_counter()
            for _ in range(reps):
                r = net(s2d, cv, sq, rl_mode=True)
            _ = float(r[0].sum().cpu())        # 同期
            dt = (time.perf_counter() - t0) / reps
        per = dt / B * 1000
        out[B] = per
        print(f"  B={B:5d}  {dt*1000:8.1f} ms/バッチ   {per:7.3f} ms/局面   "
              f"{B/dt:8.0f} 局面/秒")
    return out


def main():
    sizes = [1, 8, 32, 128, 512, 2048]
    print(f"CPU (torch threads=1, 評価と同じ多プロセス前提):")
    cpu1 = bench("cpu", sizes, threads=1)
    print(f"\nCPU (torch threads=4):")
    cpu4 = bench("cpu", sizes, threads=4)
    print(f"\nDirectML:")
    dml = bench("dml", sizes)

    print("\n" + "=" * 66)
    print("1 決定あたりの見積もり (候補 14 手 x K 回展開、局末まで残り 60 手)")
    print("展開中の局面は同時刻ぶんをまとめて 1 バッチにできると仮定する。")
    print("その場合 1 バッチの大きさは 14*K、それを 60 回 (残り手数) 繰り返す。")
    engine_us = 48.5      # 実測: エンジン 1 手
    for name, tbl in (("CPU(1thr)", cpu1), ("CPU(4thr)", cpu4), ("DirectML", dml)):
        if not tbl:
            continue
        print(f"\n  {name}")
        print(f"    {'K':>4s} {'batch':>7s} {'NN 時間':>10s} {'エンジン':>10s} {'合計/決定':>11s}")
        for K in (5, 20, 100):
            B = 14 * K
            near = min(tbl, key=lambda b: abs(b - B))
            nn_s = tbl[near] / 1000 * B * 60
            eng_s = 14 * K * 60 * engine_us / 1e6
            print(f"    {K:4d} {B:7d} {nn_s:8.2f} s {eng_s:8.2f} s {nn_s+eng_s:9.2f} s")
    print("\n  判断: 1 決定が 1 秒を超えると 600 半荘の評価が回らない")
    print("        (1 半荘に p0 の決定点は 150+、600 半荘で 90,000 決定)")
    print("=" * 66)


if __name__ == "__main__":
    main()
