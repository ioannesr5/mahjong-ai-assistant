"""s18_finished.py が 3 種類の終わり方を撃ち分けられるかを確かめる。

【なぜ要るか】この判定が誤ると 152 時間の学習が 13.1% で「完了」になる
(2026-09-01 に実際に起きた)。だから **本物の一時停止ログで 1 を返すこと** と、
**完了ログで 0 を返すこと** の両方を見る。片方だけでは
「常に未完と答える壊れた判定」を見逃す。
"""

from __future__ import annotations

import os
import tempfile

from s18_finished import verdict

TARGET = 413054


def write(text: str) -> str:
    fh = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8")
    fh.write(text)
    fh.close()
    return fh.name


PROG = "[  {s}/413,054 {p}% 795 samples/s] train=1.86 val=1.86 | 打牌=0.734\n"


def prog(step: int) -> str:
    return PROG.format(s=f"{step:,}", p=f"{step/TARGET*100:.1f}")


def test_s18_finished():
    cases = [
        ("完了 (目標に到達)",
         write(prog(410000) + prog(413000) + "\n学習完了\n"), 0),
        ("完了 (早期終了)",
         write(prog(120000) + "\n*** 早期終了: 120,500 ステップで打ち切り ***\n"), 0),
        ("完了 (max-steps 到達)",
         write(prog(97000) + "\n*** 打ち切り: max-steps 97,656 に到達しました ***\n"), 0),
        ("未完 (途中で一時停止)",
         write(prog(54000) + "\n*** [Pause] 目印ファイル により 54,050 ステップで保存して停止します ***\n"), 1),
        ("未完 (起動時の [Pause] 行だけで落ちた)",
         write(" -> [Pause] いつでも止められます\n" + prog(54000)), 1),
        ("未完 (何も言わずに落ちた)", write(prog(54000)), 1),
        ("再開後に完了 (過去の [Pause] が残っている)",
         write(prog(54000) + "*** [Pause] により 54,050 ステップで保存して停止します ***\n"
               + prog(413000) + "\n学習完了\n"), 0),
        ("ログが無い", os.path.join(tempfile.gettempdir(), "no_such_file_xyzzy.log"), 1),
    ]
    if os.path.exists("s18_v4.log"):
        cases.insert(0, ("本物: 一時停止したログ", "s18_v4.log", 1))

    ng = 0
    for name, path, want in cases:
        rc, why = verdict(path, TARGET)
        ok = rc == want
        ng += not ok
        print(f"  [{'OK' if ok else 'NG'}] {name:34s} -> {rc} ({why})")

    assert ng == 0, f"{ng} 件が想定と違う"
    assert any(verdict(p, TARGET)[0] == 0 for _, p, w in cases if w == 0), \
        "完了を 1 件も検出できていない -> 判定が常に未完と答えている"


if __name__ == "__main__":
    test_s18_finished()
    print("\n合格: 一時停止 / 完了 / 早期終了 を撃ち分けられている")
