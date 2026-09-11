"""1 腕ぶんの対局評価を、時間方向に分割して走らせる。

【なぜ Python にしたか 2026-09-12】第二十三・二十四段で同じ骨組み
(塊ごとに 8 過程を並べる -> 待つ -> 行数を見る -> 片付ける) を bash で
二度書き、二度目は診断の `tail -6 a b c` 自体が落ちて本当の失敗理由を隠した。
第二十五・二十六段ではこれを 7 腕ぶん回すので、骨組みを 1 箇所にまとめる。

【種】種 = base + slot_id*1e6 + idx。過程 p は slot_id を
[p*slots, (p+1)*slots) だけ受け持ち、塊 c は idx を
[idx_start + c*chunk, idx_start + (c+1)*chunk) だけ受け持つ。
終わったら **腕全体の種の集合が式の与える集合と完全に一致するか** を見る。
行数だけでは「過程を 1 本数え落とした」「同じ種を二重に数えた」を
区別できない (check_arm_rows.py を書いた理由と同じ)。

【完了の印】{stem}.list (断片の一覧) は全部の検査が通ってから最後に書く。
呼び出し側はこの印の有無だけを見ればよい。

【再試行】一過性の失敗 (第二十四段の DirectML の .to() のような) で
何時間もの作業を止めないよう、塊ごとに上限 --tries 回。
行数の合う断片は飛ばすので、再試行で走るのは落ちた断片だけ。

終了コード: 0 = 完了 / 1 = 失敗
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

SEED_LIMIT = 2**31 - 1


def rows_of(path):
    """データ行数。無い・読めないなら -1。"""
    try:
        with open(path, encoding="utf-8") as fh:
            return sum(1 for _ in fh) - 1
    except OSError:
        return -1


def tail(path, n=4):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()[-n:]
    except OSError:
        return ["(読めない)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True, help="出力の接頭辞")
    ap.add_argument("--base", type=int, required=True, help="種基")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--idx-start", type=int, default=0)
    ap.add_argument("--idx-count", type=int, required=True)
    ap.add_argument("--chunk", type=int, required=True, help="1 塊の idx 数")
    ap.add_argument("--ckpt-a", default="sl_baseline_frozen_v4.pth")
    ap.add_argument("--ckpt-b", default="sl_baseline_frozen.pth")
    ap.add_argument("--danger-lambda", type=float, default=0.0)
    ap.add_argument("--riichi-bias", type=float, default=0.0)
    ap.add_argument("--oracle-danger-lambda", type=float, default=0.0)
    ap.add_argument("--device", default="dml")
    ap.add_argument("--tries", type=int, default=2)
    cli = ap.parse_args()

    if cli.idx_count % cli.chunk:
        print(f"★ idx_count {cli.idx_count} が chunk {cli.chunk} で割り切れない。"
              "idx に隙間か重なりが出る")
        return 1
    n_chunks = cli.idx_count // cli.chunk
    n_slot_ids = cli.procs * cli.slots
    top = cli.base + (n_slot_ids - 1) * 1_000_000 + cli.idx_start + cli.idx_count - 1
    if top >= SEED_LIMIT:
        print(f"★ 最大の種 {top} が 2^31-1 を超える。別の種が同じ牌山になりうる")
        return 1
    if cli.idx_start + cli.idx_count > 1_000_000:
        print("★ idx が 1e6 を超え、次の slot の種域に食い込む")
        return 1
    chunk_n = cli.slots * cli.chunk
    want = n_slot_ids * cli.idx_count
    marker = f"{cli.stem}.list"
    if os.path.exists(marker):
        os.remove(marker)       # 古い印を「済んだ」と読ませない

    # 【構成の控え】行数の合う断片は「済み」として飛ばす作りなので、
    # 同じ stem を別の構成 (例: 立直 bias だけ違う) で走らせると、
    # 前の構成の断片がそのまま再利用される。種は同じなので
    # 種の集合の検査でも捕まらない。構成を控えて、食い違えば拒む。
    cfg = json.dumps({k: getattr(cli, k) for k in (
        "base", "procs", "slots", "idx_start", "idx_count", "chunk",
        "ckpt_a", "ckpt_b", "danger_lambda", "riichi_bias",
        "oracle_danger_lambda", "device")}, sort_keys=True)
    cfg_path = f"{cli.stem}.cfg"
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            old = fh.read().strip()
        if old != cfg:
            print(f"★ {cfg_path} の構成が今回と違う。別の構成の断片を再利用してしまう")
            print(f"   控え: {old}")
            print(f"   今回: {cfg}")
            return 1
    else:
        with open(cfg_path, "w", encoding="utf-8") as fh:
            fh.write(cfg + "\n")

    print(f"[arm] {cli.stem}: 種基 {cli.base} / slot 0..{n_slot_ids - 1} / "
          f"idx {cli.idx_start}..{cli.idx_start + cli.idx_count - 1} / "
          f"{n_chunks} 塊 x {cli.procs} 過程 x {chunk_n} 半荘 = {want:,}", flush=True)
    print(f"[arm]   λ={cli.danger_lambda} 立直 bias={cli.riichi_bias} "
          f"oracle λ={cli.oracle_danger_lambda}", flush=True)

    files = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for c in range(n_chunks):
        ioff = cli.idx_start + c * cli.chunk
        outs = [f"{cli.stem}_p{p}_c{c}.csv" for p in range(cli.procs)]
        files.extend(outs)
        for t in range(1, cli.tries + 1):
            todo = [p for p in range(cli.procs) if rows_of(outs[p]) != chunk_n]
            if not todo:
                break
            print(f"[arm]   塊 {c} (idx {ioff}..{ioff + cli.chunk - 1}) "
                  f"{t} 回目: 過程 {todo} {time.strftime('%H:%M:%S')}", flush=True)
            procs = []
            for p in todo:
                if os.path.exists(outs[p]):
                    os.remove(outs[p])
                cmd = [sys.executable, "batched_eval.py",
                       "--ckpt-a", cli.ckpt_a, "--ckpt-b", cli.ckpt_b,
                       "--hanchan", str(chunk_n), "--slots", str(cli.slots),
                       "--slot-offset", str(p * cli.slots),
                       "--idx-offset", str(ioff),
                       "--eval-seed", str(cli.base), "--device", cli.device,
                       "--danger-lambda", str(cli.danger_lambda),
                       # 負の値 (-1) を独立の引数にすると旗と読まれうるので = で繋ぐ
                       f"--riichi-bias={cli.riichi_bias}",
                       "--oracle-danger-lambda", str(cli.oracle_danger_lambda),
                       "--dump", outs[p]]
                log = open(f"{cli.stem}_p{p}_c{c}.out", "w", encoding="utf-8")
                procs.append((p, subprocess.Popen(cmd, stdout=log,
                                                  stderr=subprocess.STDOUT, env=env),
                              log))
            for p, pr, log in procs:
                pr.wait()
                log.close()
            bad = [p for p in todo if rows_of(outs[p]) != chunk_n]
            if not bad:
                print(f"[arm]   塊 {c} 完了 {time.strftime('%H:%M:%S')}", flush=True)
                break
            print(f"[arm]   ★ 塊 {c} で過程 {bad} が揃わなかった。各断片の末尾:", flush=True)
            for p in bad:
                print(f"     --- {cli.stem}_p{p}_c{c}.out ---")
                for line in tail(f"{cli.stem}_p{p}_c{c}.out"):
                    print(f"     {line}")
            if t == cli.tries:
                print(f"[arm] ★ 塊 {c} が {cli.tries} 回とも失敗。中止")
                return 1
            print("[arm]   30 秒待って落ちた分だけ再試行する", flush=True)
            time.sleep(30)
        for p in range(cli.procs):
            try:
                os.remove(f"{cli.stem}_p{p}_c{c}.out")
            except OSError:
                pass

    # 腕全体: 種の集合が式どおりか
    expect = {cli.base + s * 1_000_000 + i
              for s in range(n_slot_ids)
              for i in range(cli.idx_start, cli.idx_start + cli.idx_count)}
    got = set()
    dup = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                s = int(r["seed"])
                if s in got:
                    dup += 1
                got.add(s)
    if dup:
        print(f"[arm] ★ 種の重複 {dup} 件")
        return 1
    if got != expect:
        print(f"[arm] ★ 種の集合が式と違う: 余分 {len(got - expect)} / 欠け {len(expect - got)}")
        return 1
    with open(marker, "w", encoding="utf-8") as fh:
        fh.write(",".join(files) + "\n")
    print(f"[arm] {cli.stem} 完了: {len(got):,} 半荘、種の集合は式と完全一致。印 {marker}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
