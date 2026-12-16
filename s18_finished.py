"""再学習が **本当に終わったか** を判定する。0=完了 / 1=未完 / 2=誤用。

【なぜ終了コードでは駄目か 2026-09-01】
supervised_trainer.py は次の 3 つのどれでも **終了コード 0** を返す。

  1. 予算を使い切った            -> 完了
  2. 早期終了 (patience 切れ)    -> 完了
  3. sl_stop.flag で一時停止した -> **未完**

stage18_retrain.sh は rc=0 だけを見て完了印 s18_done_v4.txt を書いていた。
そのため 2026-09-01 20:36、利用者の要請で 13.1% (step 54,050) で一時停止した
だけなのに「=== 第十八段 完了 ===」と記録し、印まで書いてしまった。

このまま気付かなければ:
  * stage18_retrain.sh は次回「既に完了している」と言って **再開しない**
  * 見張りの s18_done() も真になり、見張りは即座に終了する
  * 152 時間の学習が 13.1% で「完了」したことになる

CLAUDE.md 第五条 (ファイルの存在は完了ではない) と同じ罠の別の顔。
向こうは「途中まで書かれた .npy」、こちらは「途中で止めた実行」。

【判定の根拠】ログの終わり方を見る。
  *** [Pause] ... により N ステップで保存して停止します ***   -> 未完
  *** 早期終了: N ステップで打ち切り ***                      -> 完了
  *** 打ち切り: max-steps N に到達しました ***                -> 完了
どれも無ければ、最後に検証した step が目標に届いているかで決める。

usage: python s18_finished.py <ログ> <目標ステップ数>
"""

from __future__ import annotations

import os
import re
import sys

PAUSE = "*** [Pause]"
EARLY = "早期終了:"
MAXST = "打ち切り: max-steps"


def verdict(path: str, target: int, slack: int = 2000) -> tuple[int, str]:
    if not os.path.exists(path):
        return 1, f"ログが無い: {path}"
    with open(path, encoding="utf-8", errors="replace") as fh:
        s = fh.read().replace("\r", "\n")

    hits = list(re.finditer(r"\[\s*([\d,]+)/[\d,]+\s+[\d.]+%", s))
    steps = [int(m.group(1).replace(",", "")) for m in hits]
    last = max(steps) if steps else 0
    last_prog_pos = hits[-1].start() if hits else -1

    # 終端メッセージのうち **最後に現れたもの** が、その実行の終わり方。
    pos = {k: s.rfind(k) for k in (PAUSE, EARLY, MAXST)}
    latest = max(pos, key=lambda k: pos[k])
    if pos[latest] < 0:
        latest = None

    # 【古い [Pause] を引きずらないこと】ログに追記して再開した場合、
    # 前回の一時停止メッセージがそのまま残る。その後さらに学習が進んでいれば
    # (= 進捗行が [Pause] より後にある) その一時停止は過去のものなので無視する。
    # これを入れないと「再開して完走した」が「一時停止のまま」と誤判定される。
    if latest == PAUSE and pos[PAUSE] < last_prog_pos:
        latest = None

    if latest == PAUSE:
        return 1, f"一時停止で終わっている (step {last:,}/{target:,})"
    if latest in (EARLY, MAXST):
        return 0, f"{latest.rstrip(':')} で完了 (step {last:,})"
    if last >= target - slack:
        return 0, f"目標に到達して完了 (step {last:,}/{target:,})"
    return 1, f"目標に届いていない (step {last:,}/{target:,})"


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: python s18_finished.py <ログ> <目標ステップ数>", file=sys.stderr)
        sys.exit(2)
    try:
        target = int(sys.argv[2])
    except ValueError:
        print("目標ステップ数が整数でない", file=sys.stderr)
        sys.exit(2)
    rc, why = verdict(sys.argv[1], target)
    print(f"  {'完了' if rc == 0 else '未完'}: {why}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
