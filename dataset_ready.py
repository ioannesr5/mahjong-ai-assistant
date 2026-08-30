"""h5 のスプリットが **最後まで書けているか** を判定する。0=完成 / 1=未完 / 2=誤用。

【なぜファイルの有無では駄目か】data_builder は DatasetWriter を mode="w" で開くので、
**構築を始めた瞬間に train_dataset.h5 が存在する**。中身は空でも存在する。
CLAUDE.md 第五条と同じ罠で、存在を完了の証拠にすると
「まだ書いている途中の h5 で学習を始める」ことになる。

完了の証拠は writer.close() が最後に書く属性 (report / build_time) と、
最後に構築されるスプリット (test) の存在。
data_builder は train -> val -> test の順に作るので、test が閉じていれば全部済み。
"""

from __future__ import annotations

import os
import sys

import h5py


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


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python dataset_ready.py <出力ディレクトリ>", file=sys.stderr)
        sys.exit(2)
    d = sys.argv[1]
    names = ("train", "val", "test")
    done = {n: split_done(os.path.join(d, f"{n}_dataset.h5")) for n in names}
    for n in names:
        print(f"  {n:6s} {'完了' if done[n] else '未完'}")
    sys.exit(0 if all(done.values()) else 1)


if __name__ == "__main__":
    main()
