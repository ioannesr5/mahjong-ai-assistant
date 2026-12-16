"""h5 のスプリットが **最後まで書けているか** を判定する。0=完成 / 1=未完 / 2=誤用。

【なぜファイルの有無では駄目か】data_builder は DatasetWriter を mode="w" で開くので、
**構築を始めた瞬間に train_dataset.h5 が存在する**。中身は空でも存在する。
CLAUDE.md 第五条と同じ罠で、存在を完了の証拠にすると
「まだ書いている途中の h5 で学習を始める」ことになる。

完了の証拠は writer.close() が最後に書く属性 (report / build_time) と、
最後に構築されるスプリット (test) の存在。
data_builder は train -> val -> test の順に作るので、test が閉じていれば全部済み。

【分片式 (data_builder_sharded.py) の判定 2026-09-15】
分片式は 全分片の完成 -> split ごとの VDS の組立 -> build_manifest.json の順に書く。
**組立の後、manifest の前で落ちる** と、VDS には report / build_time の属性があるので
上の split_done は「完成」と答えてしまう。だから出力ディレクトリに分片式の痕跡
(build_config.json / 分片ファイル / manifest) が一つでもあれば、manifest を必須にする。
さらに VDS は **分片ファイルが欠けてもその範囲を例外なしに 0 で返す** (実測) ので、
manifest に載った全分片の存在と行数を確かめる。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import h5py

MANIFEST = "build_manifest.json"


def split_done(path: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with h5py.File(path, "r") as f:
            if "report" not in f.attrs or "build_time" not in f.attrs:
                return False
            return f["target_action"].shape[0] > 0
    except Exception:
        return False        # 書き込み中で開けないこともある。その場合は未完扱い


def is_sharded(d: str) -> bool:
    return (os.path.exists(os.path.join(d, MANIFEST))
            or os.path.exists(os.path.join(d, "build_config.json"))
            or bool(glob.glob(os.path.join(d, "*_shard_*.h5*"))))


def sharded_status(d: str) -> tuple[bool, str]:
    man = os.path.join(d, MANIFEST)
    if not os.path.exists(man):
        return False, f"{MANIFEST} が無い (構築が終わっていない、または一時停止中)"
    try:
        with open(man, encoding="utf-8") as fh:
            m = json.load(fh)
    except Exception as exc:
        return False, f"{MANIFEST} が読めない ({type(exc).__name__})"
    if not m.get("complete"):
        return False, f"{MANIFEST} に complete が無い"
    for sp in ("train", "val", "test"):
        info = m.get("splits", {}).get(sp)
        if info is None:
            return False, f"{MANIFEST} に {sp} が無い"
        vds = os.path.join(d, f"{sp}_dataset.h5")
        if not os.path.exists(vds):
            return False, f"{sp}_dataset.h5 が無い"
        for sh in info["shards"]:
            p = os.path.join(d, sh["file"])
            if not os.path.exists(p):
                return False, (f"分片 {sh['file']} が無い "
                               "(VDS はその範囲を黙って 0 で返すので、これは未完)")
            try:
                with h5py.File(p, "r") as g:
                    if int(g.attrs.get("shard_complete", 0)) != 1:
                        return False, f"分片 {sh['file']} に shard_complete=1 が無い"
                    n = g["target_action"].shape[0]
                    for ds_name in g.keys():
                        if g[ds_name].shape[0] != n:
                            return False, f"分片 {sh['file']} の列 {ds_name} 行数 {g[ds_name].shape[0]} != {n}"
            except Exception as exc:
                return False, f"分片 {sh['file']} が開けない ({type(exc).__name__})"
            if n != sh["rows"]:
                return False, f"分片 {sh['file']} の行数 {n} が manifest の {sh['rows']} と違う"
        try:
            with h5py.File(vds, "r") as f:
                n = f["target_action"].shape[0]
        except Exception as exc:
            return False, f"{sp}_dataset.h5 が開けない ({type(exc).__name__})"
        if n != info["rows"]:
            return False, f"{sp}_dataset.h5 の行数 {n} が manifest の {info['rows']} と違う"
    return True, "全分片と VDS が manifest どおり"


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python dataset_ready.py <出力ディレクトリ>", file=sys.stderr)
        sys.exit(2)
    d = sys.argv[1]
    if is_sharded(d):
        ok, why = sharded_status(d)
        print(f"  分片式 {'完了' if ok else '未完'}: {why}")
        sys.exit(0 if ok else 1)
    names = ("train", "val", "test")
    done = {n: split_done(os.path.join(d, f"{n}_dataset.h5")) for n in names}
    for n in names:
        print(f"  {n:6s} {'完了' if done[n] else '未完'}")
    sys.exit(0 if all(done.values()) else 1)


if __name__ == "__main__":
    main()
