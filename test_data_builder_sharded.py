"""data_builder_sharded.py の一時停止・再開・切分保持・読み込み側の閂を、
実際の牌譜の小さな部分集合 (2024 と 2019 から 60 局ずつ) で確かめる。

確かめること:
   1. 一息の構築: 終了コード 0、manifest あり、dataset_ready 0
   2. 分片の途中で止める: 3、manifest なし、途中の分片は残らない、目印は消える、dataset_ready 1
   3. 構成を変えて再開しようとすると拒む (1)
   4. 同じコマンドで再開: 0、済みの分片を飛ばす、**一息の構築と全列逐行一致**
   5. 分片の境界で止める: その分片は完成させてから 3 -> 再開 -> 一致
   6. 比較の検出力: 1 要素だけ違えば一致しないと出る
   7. 分片を 1 つ消す: VDS は例外なしに 0 を返す (罠の再現) / dataset_ready 1 / 学習器が拒む
   8. manifest だけ無い (組立の後、印の前で落ちた): dataset_ready 1
   9. 保つべき切分の摘要が違う: 1
  10. 保った 2024 の val/test が train に入っていない
  11. call_negative_rate != 1.0: 1
  12. 既存の data_v4 に対する dataset_ready は従来どおり 0 (旧来の経路を壊していない)

usage: python test_data_builder_sharded.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import data_builder as DB  # noqa: E402
import data_builder_sharded as SB  # noqa: E402

N_PER_YEAR = 60
SHARD = 10
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
COUNT = [0]


def check(name, cond, detail=""):
    COUNT[0] += 1
    print(f"  [{'OK' if cond else 'NG'}] {name}", flush=True)
    if not cond:
        if detail:
            print(detail)
        raise SystemExit(f"★ {name}")


def setup(tmp):
    logs = os.path.join(tmp, "logs")
    for year in ("2024_mjai", "2019_mjai"):
        dst = os.path.join(logs, year)
        os.makedirs(dst)
        for p in SB.list_logs(os.path.join(REPO, "data", "logs", year))[:N_PER_YEAR]:
            shutil.copy(p, dst)
    # 保つべき切分の摘要を旧手順で作る (本番では data_v4 の h5 属性がこれに当たる)
    kept = SB.legacy_split(SB.list_logs(os.path.join(logs, "2024_mjai")), 20260818)
    with open(os.path.join(tmp, "digests.json"), "w", encoding="utf-8") as fh:
        json.dump({sp: DB.manifest_digest(kept[sp]) for sp in SB.SPLITS}, fh)
    return logs, kept


def build(tmp, logs, out, *extra, digests=None):
    cmd = [sys.executable, os.path.join(REPO, "data_builder_sharded.py"),
           "--logs", logs, "--out", out,
           "--preserve-dir", os.path.join(logs, "2024_mjai"),
           "--preserve-from", digests or os.path.join(tmp, "digests.json"),
           "--shard-games", str(SHARD), "--workers", "4",
           "--stop-file", os.path.join(tmp, "stop.flag"), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=tmp, env=ENV)
    return r.returncode, r.stdout + r.stderr


def ready(d):
    r = subprocess.run([sys.executable, os.path.join(REPO, "dataset_ready.py"), d],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV)
    return r.returncode, r.stdout + r.stderr


def read_all(out):
    res = {}
    for sp in SB.SPLITS:
        with h5py.File(os.path.join(out, f"{sp}_dataset.h5"), "r") as f:
            res[sp] = {name: f[name][:] for name in DB.FIELDS}
    return res


def diff_all(a, b):
    return [f"{sp}.{name}" for sp in SB.SPLITS for name in DB.FIELDS
            if a[sp][name].shape != b[sp][name].shape or not np.array_equal(a[sp][name], b[sp][name])]


def shard(out, k):
    return os.path.join(out, SB.shard_name("train", k))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        logs, kept = setup(tmp)
        flag = os.path.join(tmp, "stop.flag")
        total_shards = 13      # train 108 局 -> 11 片 / val 6 -> 1 / test 6 -> 1

        print("=== 1. 一息の構築 ===")
        out1 = os.path.join(tmp, "out_full")
        rc, log = build(tmp, logs, out1)
        check("終了コード 0", rc == 0, log[-2000:])
        check("manifest がある", os.path.exists(os.path.join(out1, SB.MANIFEST)))
        rc_r, lr = ready(out1)
        check("dataset_ready 0", rc_r == 0, lr)
        ref = read_all(out1)
        n_train = ref["train"]["target_action"].shape[0]
        print(f"     train {n_train:,} 行 / val {ref['val']['target_action'].shape[0]:,} / "
              f"test {ref['test']['target_action'].shape[0]:,}")

        print("=== 2. 分片の途中で止める (25 局目 = 分片 2 の途中) ===")
        out2 = os.path.join(tmp, "out_mid")
        rc, log = build(tmp, logs, out2, "--debug-stop-after-games", "25")
        check("終了コード 3", rc == 3, log[-2000:])
        check("manifest が無い", not os.path.exists(os.path.join(out2, SB.MANIFEST)))
        check("分片 0, 1 は完成", os.path.exists(shard(out2, 0)) and os.path.exists(shard(out2, 1)))
        check("分片 2 は無い", not os.path.exists(shard(out2, 2)))
        check(".tmp が残っていない", not [f for f in os.listdir(out2) if f.endswith(".tmp")])
        check("目印は消された", not os.path.exists(flag))
        rc_r, lr = ready(out2)
        check("dataset_ready 1 (未完)", rc_r == 1, lr)

        print("=== 3. 構成を変えて再開 -> 拒む ===")
        rc, log = build(tmp, logs, out2, "--shard-games", "20")
        check("終了コード 1", rc == 1, log[-1500:])
        check("構成違いと言う", "構成と今回の構成が違う" in log, log[-1500:])

        print("=== 4. 同じコマンドで再開 -> 一息と逐行一致 ===")
        rc, log = build(tmp, logs, out2)
        check("終了コード 0", rc == 0, log[-2000:])
        check("済みの 2 片を飛ばした", f"全 {total_shards} 片のうち 2 片済み" in log, log[:1500])
        bad = diff_all(ref, read_all(out2))
        check("全列逐行一致", not bad, str(bad))
        rc_r, lr = ready(out2)
        check("dataset_ready 0", rc_r == 0, lr)

        print("=== 5. 分片の境界で止める (20 局目 = 分片 1 の最後) ===")
        out3 = os.path.join(tmp, "out_edge")
        rc, log = build(tmp, logs, out3, "--debug-stop-after-games", "20")
        check("終了コード 3", rc == 3, log[-2000:])
        check("分片 1 は完成させてから止まった", os.path.exists(shard(out3, 1)) and not os.path.exists(shard(out3, 2)))
        rc, log = build(tmp, logs, out3)
        check("再開 0", rc == 0, log[-2000:])
        bad = diff_all(ref, read_all(out3))
        check("全列逐行一致", not bad, str(bad))

        print("=== 6. 比較の検出力 ===")
        tampered = {sp: {k: v.copy() for k, v in d.items()} for sp, d in ref.items()}
        tampered["train"]["target_action"][7] += 1
        check("1 要素だけ違えば検出する", diff_all(ref, tampered) == ["train.target_action"])

        print("=== 7. 分片を 1 つ消す ===")
        out4 = os.path.join(tmp, "out_missing")
        shutil.copytree(out1, out4)
        with open(os.path.join(out4, SB.MANIFEST), encoding="utf-8") as fh:
            man = json.load(fh)
        shards = man["splits"]["train"]["shards"]
        start = sum(s["rows"] for s in shards[:3])
        n3 = shards[3]["rows"]
        os.remove(shard(out4, 3))
        with h5py.File(os.path.join(out4, "train_dataset.h5"), "r") as f:
            seg = f["state_bin"][start:start + n3]
        check("罠の再現: VDS は例外なしに 0 を返す", n3 > 0 and not seg.any())
        rc_r, lr = ready(out4)
        check("dataset_ready 1", rc_r == 1, lr)
        check("欠けた分片を名指しする", "train_shard_0003.h5" in lr, lr)
        import supervised_trainer as ST
        msg = ""
        try:
            ST.MahjongSupervisedDataset(os.path.join(out4, "train_dataset.h5"))
            raised = False
        except SystemExit as exc:
            raised, msg = True, str(exc)
        check("学習器の読み込みが拒む", raised and "train_shard_0003.h5" in msg, msg)
        ok_ds = ST.MahjongSupervisedDataset(os.path.join(out1, "train_dataset.h5"))
        check("揃った VDS は学習器が読める", len(ok_ds) == n_train)

        print("=== 8. manifest だけ無い (組立の後、印の前で落ちた) ===")
        out5 = os.path.join(tmp, "out_nomanifest")
        shutil.copytree(out1, out5)
        os.remove(os.path.join(out5, SB.MANIFEST))
        rc_r, lr = ready(out5)
        check("dataset_ready 1 (VDS の属性に騙されない)", rc_r == 1, lr)

        print("=== 9. 保つべき切分の摘要が違う ===")
        with open(os.path.join(tmp, "digests.json"), encoding="utf-8") as fh:
            dig = json.load(fh)
        dig["val"] = "0" * 64
        badj = os.path.join(tmp, "bad_digests.json")
        with open(badj, "w", encoding="utf-8") as fh:
            json.dump(dig, fh)
        rc, log = build(tmp, logs, os.path.join(tmp, "out_bad"), digests=badj)
        check("終了コード 1", rc == 1, log[-1500:])
        check("再現できないと言う", "再現できない" in log, log[-1500:])

        print("=== 10. 切分の不変条件 ===")
        ns = argparse.Namespace(logs=logs, preserve_dir=os.path.join(logs, "2024_mjai"),
                                preserve_seed=20260818, no_preserve_split=False, seed=20260818,
                                preserve_from=os.path.join(tmp, "digests.json"))
        plan, _info = SB.plan_splits(ns)
        base = lambda L: {os.path.basename(p) for p in L}  # noqa: E731
        check("保った val/test は train に居ない",
              not ((base(kept["val"]) | base(kept["test"])) & base(plan["train"])))
        check("保った各 split は計画の同じ split に入っている",
              all(base(kept[sp]) <= base(plan[sp]) for sp in SB.SPLITS))
        check("計画は全 120 局を 1 回ずつ", sum(len(plan[sp]) for sp in SB.SPLITS) == 2 * N_PER_YEAR)

        print("=== 11. call_negative_rate != 1.0 -> 拒む ===")
        rc, log = build(tmp, logs, os.path.join(tmp, "out_rate"), "--call-negative-rate", "0.5")
        check("終了コード 1", rc == 1, log[-1500:])

    print("=== 12. 既存 data_v4 の dataset_ready は従来どおり ===")
    rc_r, lr = ready(os.path.join(REPO, "data_v4"))
    check("0 (旧来の経路)", rc_r == 0, lr)
    print(f"\n=== {COUNT[0]} 項目すべて通った ===")


if __name__ == "__main__":
    main()
