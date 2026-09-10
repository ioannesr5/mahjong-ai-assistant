"""--idx-offset の物差しの突き合わせ。

【何を証明したいのか】1 腕を idx 方向に分けて走らせた結果が、
一息に走らせた結果と **逐行同じ** であること。同じでなければ
「途中で落ちても失う量を減らす」という目的のために
種の集合を静かに変えてしまったことになり、第二十一段までの数と
地続きでなくなる。

【検出力を先に確かめる】比べる前に「違うものは違うと出る」ことを見る。
idx_offset を別の値にした走りは **種が違うので結果も違う** はず。
これが出ないなら、比較そのものが何も見ていない
(第十三段: 効かない旗を渡して「一致した」と喜んだ事故)。

【守衛も落ちることを見る】idx_offset が負、および
idx_offset + per_slot が 1e6 を超える場合は拒むこと。
後者は次の slot_id の種域に食い込んで種が重複する。

使い方: python verify_idx_offset.py
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile

CKPT_A = "sl_baseline_frozen_v4.pth"
CKPT_B = "sl_baseline_frozen.pth"
DEVICE = os.environ.get("VERIFY_DEVICE", "cpu")
BASE = 900000000          # 検証専用。どの段でも使っていない
SLOTS = 4
PER_TOTAL = 6             # 1 slot あたり 6 半荘 -> 合計 24


def run(tag, hanchan, idx_offset, tmpdir):
    out = os.path.join(tmpdir, f"{tag}.csv")
    cmd = [sys.executable, "batched_eval.py",
           "--ckpt-a", CKPT_A, "--ckpt-b", CKPT_B,
           "--hanchan", str(hanchan), "--slots", str(SLOTS),
           "--eval-seed", str(BASE), "--idx-offset", str(idx_offset),
           "--device", DEVICE, "--dump", out]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if p.returncode != 0:
        print(p.stdout[-2000:])
        print(p.stderr[-2000:])
        raise SystemExit(f"★ {tag} が落ちた (rc={p.returncode})")
    return out


def load(path):
    with open(path, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        return {int(r["seed"]): (int(r["rank"]), int(r["net"])) for r in rd}


def expect_reject(tag, hanchan, idx_offset, tmpdir):
    """守衛が本当に落とすか。落ちなければこちらが失敗。"""
    out = os.path.join(tmpdir, f"{tag}.csv")
    cmd = [sys.executable, "batched_eval.py",
           "--ckpt-a", CKPT_A, "--ckpt-b", CKPT_B,
           "--hanchan", str(hanchan), "--slots", str(SLOTS),
           "--eval-seed", str(BASE), "--idx-offset", str(idx_offset),
           "--device", DEVICE, "--dump", out]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if p.returncode == 0:
        raise SystemExit(f"★ {tag}: 守衛が落とさなかった。守衛が効いていない")
    msg = (p.stdout + p.stderr).strip().splitlines()
    tail = msg[-1] if msg else "(出力なし)"
    print(f"  {tag}: 拒んだ (rc={p.returncode})  {tail}")


def main():
    for f in (CKPT_A, CKPT_B, "batched_eval.py"):
        if not os.path.exists(f):
            raise SystemExit(f"★ {f} が無い")

    with tempfile.TemporaryDirectory() as tmp:
        print("=== 0. 守衛が落ちることを先に見る ===")
        expect_reject("neg", SLOTS * PER_TOTAL, -1, tmp)
        # 1 slot あたり 6 なので、999_999 + 6 = 1_000_005 > 1e6
        expect_reject("spill", SLOTS * PER_TOTAL, 999_999, tmp)

        print()
        print("=== 1. 一息に走らせる (idx 0..5) ===")
        whole = load(run("whole", SLOTS * PER_TOTAL, 0, tmp))
        print(f"  {len(whole)} 行")

        print()
        print("=== 2. 検出力: idx をずらせば結果は違うはず ===")
        shifted = load(run("shifted", SLOTS * PER_TOTAL, 100, tmp))
        overlap = set(whole) & set(shifted)
        if overlap:
            raise SystemExit(f"★ idx を 100 ずらしたのに種が {len(overlap)} 個重なった")
        print(f"  種は {len(whole)} 個とも別物。比較に検出力がある")

        print()
        print("=== 3. 3 分割して走らせる (idx 0-1 / 2-3 / 4-5) ===")
        parts = {}
        for k, off in enumerate((0, 2, 4)):
            d = load(run(f"part{k}", SLOTS * 2, off, tmp))
            print(f"  断片 {k}: idx_offset={off}  {len(d)} 行")
            dup = set(parts) & set(d)
            if dup:
                raise SystemExit(f"★ 断片 {k} が既出の種を {len(dup)} 個含む")
            parts.update(d)

        print()
        print("=== 4. 逐行の突き合わせ ===")
        if set(parts) != set(whole):
            only_w = sorted(set(whole) - set(parts))[:5]
            only_p = sorted(set(parts) - set(whole))[:5]
            raise SystemExit(f"★ 種の集合が違う。一息のみ {only_w} / 分割のみ {only_p}")
        bad = [s for s in whole if parts[s] != whole[s]]
        print(f"  種の集合: 一致 ({len(whole)} 個)")
        print(f"  順位と点棒: 一致 {len(whole) - len(bad)}/{len(whole)}")
        if bad:
            for s in bad[:5]:
                print(f"    種 {s}: 一息 {whole[s]} / 分割 {parts[s]}")
            raise SystemExit("★ 分割した結果が一息と違う。使ってはいけない")

    print()
    print("=== 通った。--idx-offset は種の集合を変えない ===")
    with open("idx_offset_verified.txt", "w", encoding="utf-8") as fh:
        fh.write(f"idx_offset verified device={DEVICE} n={SLOTS * PER_TOTAL} "
                 f"base={BASE}\n")
    print("印: idx_offset_verified.txt")


if __name__ == "__main__":
    main()
