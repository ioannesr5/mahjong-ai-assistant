"""
学習 1 ステップの内訳を測る (どこで時間を使っているかを確定させる)

DirectML はカーネル起動のオーバーヘッドが大きく、
「GPU の演算性能」ではなく「カーネルを何回起動したか」で速度が決まることが多い。
このモデルは 18 ブロック x 数演算 = 前向きだけで 100 回以上、
さらに DirectMLSafeAdamW は 235 個のパラメータテンソルを Python ループで
1 つずつ更新するので、optimizer.step() だけで数千回の起動になりうる。

内訳が分かれば打つ手が決まる:
  * forward/backward が支配的 -> バッチを大きくして起動回数を償却する
  * optimizer が支配的       -> accumulation-steps を増やして更新回数を減らす
  * どちらでもない           -> データ供給側 (worker 数、ディスク) を疑う

usage:
    python bench_step.py                      # 既定 (batch 512)
    python bench_step.py --batch-sizes 256 512 1024
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from models import DirectMLSafeAdamW, SmartMahjongMultiTaskNet, masked_log_probs


def _use_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def make_batch(batch_size: int, device):
    state = torch.rand(batch_size, 256, 4, 9, device=device)
    cond = torch.rand(batch_size, 16, device=device)
    seq = torch.randint(0, 272, (batch_size, 72), device=device)
    mask = torch.zeros(batch_size, 54, device=device)
    mask[:, :14] = 1.0
    target = torch.randint(0, 14, (batch_size,), device=device)
    return state, cond, seq, mask, target


def bench(batch_size: int, device, iters: int = 12) -> dict:
    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, dropout_p=0.30).to(device)
    model.train()
    optimizer = DirectMLSafeAdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    state, cond, seq, mask, target = make_batch(batch_size, device)

    def forward_backward():
        logits, value, tenpai, danger, waits = model(state, cond, seq, rl_mode=False)
        log_probs, _ = masked_log_probs(logits, mask)
        loss = -log_probs.gather(1, target.unsqueeze(1)).mean()
        loss = loss + value.mean() + tenpai.mean() + danger.mean() + waits.mean()
        loss.backward()

    # ウォームアップ
    for _ in range(3):
        forward_backward()
        optimizer.step()
        optimizer.zero_grad()

    t0 = time.time()
    for _ in range(iters):
        forward_backward()
        optimizer.zero_grad()
    fb = (time.time() - t0) / iters

    forward_backward()  # 勾配を作っておく
    t0 = time.time()
    for _ in range(iters):
        optimizer.step()
    opt = (time.time() - t0) / iters
    optimizer.zero_grad()

    return {"batch": batch_size, "fb": fb, "opt": opt}


def main() -> int:
    _use_utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--accumulation-steps", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()

    try:
        import torch_directml

        device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
        name = torch_directml.device_name(0) if torch_directml.is_available() else "CPU"
    except ImportError:
        device, name = torch.device("cpu"), "CPU"
    print(f"デバイス: {name}")

    params = sum(p.numel() for p in SmartMahjongMultiTaskNet(num_blocks=18).parameters())
    tensors = len(list(SmartMahjongMultiTaskNet(num_blocks=18).parameters()))
    print(f"パラメータ {params:,} / テンソル {tensors} 個 "
          f"(optimizer は毎回この数だけ Python ループを回す)")

    results = []
    print()
    print(f"{'batch':>6}{'fwd+bwd':>12}{'optimizer':>12}{'合計':>10}{'samples/s':>12}")
    print("-" * 54)
    for batch_size in args.batch_sizes:
        try:
            r = bench(batch_size, device)
        except RuntimeError as exc:
            print(f"{batch_size:>6}  失敗 ({type(exc).__name__}: {str(exc)[:40]})")
            continue
        total = r["fb"] + r["opt"]
        results.append(r)
        print(f"{batch_size:>6}{r['fb'] * 1000:>10.0f}ms{r['opt'] * 1000:>10.0f}ms"
              f"{total * 1000:>8.0f}ms{batch_size / total:>12.0f}")

    if not results:
        return 1

    best = max(results, key=lambda r: r["batch"] / (r["fb"] + r["opt"]))
    print()
    print(f"最良のバッチサイズ: {best['batch']}")

    print()
    print("accumulation-steps を変えたときの見込み (optimizer の呼び出し回数が減る):")
    print(f"{'accum':>7}{'実効バッチ':>12}{'samples/s':>12}{'改善':>10}")
    print("-" * 43)
    base = None
    for accum in args.accumulation_steps:
        per_batch = best["fb"] + best["opt"] / accum
        sps = best["batch"] / per_batch
        base = base or sps
        print(f"{accum:>7}{best['batch'] * accum:>12,}{sps:>12.0f}{(sps / base - 1) * 100:>9.1f}%")

    opt_share = best["opt"] / (best["fb"] + best["opt"])
    print()
    if opt_share > 0.25:
        print(f"-> optimizer が全体の {opt_share:.0%} を占めている。")
        print("   accumulation-steps を増やすのが最も効く (実効バッチが増える点には注意)。")
    else:
        print(f"-> optimizer は全体の {opt_share:.0%} しかない。")
        print("   forward/backward が支配的なので、バッチサイズの調整以外に打つ手は少ない。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
