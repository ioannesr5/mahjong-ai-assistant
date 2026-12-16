"""評価の連鎖が **黙って止まった** ことを検出して知らせる。

【なぜ要るか 2026-08-29】
第八段の orc05 で 16 worker 中 4 本が例外で死に、親は result_queue.get() で
待ち続けた。CPU 0.9% のまま約 4 時間。私の唤醒器は「成功したら発火」しか
見ていなかったので、利用者が「負荷が無い」と気付くまで誰も分からなかった。

【何を見るか】ファイルの更新時刻ではなく **CPU を見る**。
評価の tqdm は worker が 1 本終わるたびにしか書かないので、正常でも
60 分以上ログが動かないことがある (実測 1 本目の完了まで 1:03:33)。
更新時刻を基準にすると閾値を 100 分より長く取るしかなく、検出が遅い。
一方で止まったときは **プロセスは生きているのに CPU がほぼ 0** になる。
これは正常時 (16 worker で 50〜100%) と桁で違うので、数分で判定できる。

【終わり方は 3 通り】どれでも標準出力に理由を書いて終了する:
  - 完了     : 完了マーカーのファイルができた
  - 連鎖消失 : 対象プロセスが 1 つも居ない
  - 停滞     : プロセスは居るのに CPU がほぼ 0 の状態が続いた
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import sys
import time

import psutil


def matching(pattern: str, with_children: bool = False) -> list[psutil.Process]:
    """目印に一致するプロセス。with_children なら子孫も含める。

    【子孫を含める理由 2026-08-29】評価の実体は multiprocessing の spawn で
    起動した 16 本の子で、その cmdline は `from multiprocessing.spawn import
    spawn_main ...` であって "rl_ppo_trainer" を含まない。
    親だけ見ると、親は result_queue.get() で待っているだけなので
    **正常時でも CPU 0%** になり、番犬が常に誤報する。
    最初に書いたときこれで即座に誤報した。

    【自分を除く理由 2026-08-30】番犬自身の cmdline には
    `--pattern rl_ppo_trainer` のように **目印そのものが載っている**。
    除かないと番犬は必ず自分を数え、しかも自分は sleep しているので CPU 0% になる。
    第十三段で `--pattern "cache_trunk_features|head_probe"` を渡したとき、
    走行中にもかかわらず「プロセス 3 個 / CPU 0.0% / 停滞の疑い」と誤報して発覚した。

    【正規表現を許す理由】1 本の連鎖で複数のスクリプトが順に走ることがある。
    `a|b` と書けるようにする。素の目印 (`rl_ppo_trainer`) は
    そのまま正規表現として解釈しても同じ挙動になる。
    """
    rx = re.compile(pattern)
    me_proc = psutil.Process()
    safe = {me_proc.pid} | {p.pid for p in me_proc.parents()}
    out = []
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if p.pid in safe:
                continue
            cl = p.info["cmdline"] or []
            if any(rx.search(c) for c in cl):
                out.append(p)
                if with_children:
                    out.extend(p.children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    # 重複を除く
    seen, uniq = set(), []
    for p in out:
        if p.pid not in seen:
            seen.add(p.pid)
            uniq.append(p)
    return uniq


def cpu_of(procs, seconds: float) -> float:
    for p in procs:
        try:
            p.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    time.sleep(seconds)
    total = 0.0
    for p in procs:
        try:
            total += p.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--done", required=True, help="これができたら正常終了とみなすファイル")
    ap.add_argument("--pattern", default="rl_ppo_trainer", help="監視するプロセスの目印")
    ap.add_argument("--chain", default="stage", help="連鎖スクリプト側の目印 (走行の合間の判定用)")
    ap.add_argument("--idle-percent", type=float, default=5.0,
                    help="これを下回ったら「働いていない」とみなす合計 CPU")
    ap.add_argument("--strikes", type=int, default=3, help="連続で何回 idle なら停滞と判定するか")
    ap.add_argument("--interval", type=int, default=300, help="確認の間隔 (秒)")
    cli = ap.parse_args()

    print(f"[watchdog] 開始 {now()}  完了マーカー={cli.done}  "
          f"idle<{cli.idle_percent}% x{cli.strikes} 回で停滞と判定", flush=True)
    strikes = 0
    while True:
        if os.path.exists(cli.done):
            print(f"[watchdog] 完了 {now()}  {cli.done} ができた", flush=True)
            return

        evals = matching(cli.pattern, with_children=True)
        chain = matching(cli.chain)
        if not evals and not chain:
            print(f"[watchdog] 連鎖が消えた {now()}  "
                  f"対象プロセスが 1 つも居ないのに {cli.done} が無い", flush=True)
            return

        # 走行の合間 (次の走行を起動する直前) は eval が居ないのが正常なので、
        # 連鎖スクリプトが生きている限り idle 判定はしない。
        if not evals:
            strikes = 0
            print(f"[watchdog] {now()}  走行の合間 (連鎖 {len(chain)} 本は生存)", flush=True)
            time.sleep(cli.interval)
            continue

        cpu = cpu_of(evals, 5.0)
        if cpu < cli.idle_percent:
            strikes += 1
            print(f"[watchdog] {now()}  ★ CPU {cpu:.1f}% / プロセス {len(evals)} 個 (子孫込み)  "
                  f"停滞の疑い {strikes}/{cli.strikes}", flush=True)
            if strikes >= cli.strikes:
                print(f"[watchdog] 停滞と判定 {now()}", flush=True)
                print(f"  プロセスは {len(evals)} 個生きているのに CPU が "
                      f"{cli.idle_percent}% 未満の状態が {cli.strikes} 回続いた。", flush=True)
                print("  前例 (2026-08-29): worker が例外で死に、親が "
                      "result_queue.get() で無限に待っていた。", flush=True)
                return
        else:
            # 健全でも必ず 1 行残す。無言だと「番犬が生きているのか」
            # 「本当に測れているのか」が分からず、番犬自体を信用できない。
            note = "  (疑いを解除)" if strikes else ""
            print(f"[watchdog] {now()}  CPU {cpu:.1f}% / プロセス {len(evals)} 個{note}", flush=True)
            strikes = 0
        time.sleep(cli.interval)


if __name__ == "__main__":
    main()
