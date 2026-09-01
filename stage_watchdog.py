"""第十六段・第十七段の連鎖を見張り、落ちていたら再開させる。

【設計の前提 — 過去に踏んだ罠】

1. **「検査が失敗した」を「条件が偽」と読まない。** (CLAUDE.md 第三条)
   2026-08-31、待ち受けの `pgrep -f xxx || 死んだとみなす` が、
   この環境に pgrep が無い (127) せいで誤報し、生きている処理を止めさせた。
   ここでは生存確認を「生きている / いない / 確認できなかった」の 3 状態で扱い、
   3 番目では **何もしない**。

2. **自分自身を数えない。** (CLAUDE.md 第四条)
   stall_watchdog.py は `--pattern rl_ppo_trainer` という目印が
   自分のコマンドラインに入っているせいで、ずっと自分を勘定していた。
   ここでは目印を argv ではなくファイル内に持ち、さらに自分と祖先を除く。

3. **止まっていても殺さない。** 進捗が進まないときは警告を書くだけ。
   殺す判断は人間に残す。過去に誤報を信じて生きている処理を殺している。

4. **完了の印はファイルの存在ではなく、最後に書かれるもの。** (CLAUDE.md 第五条)
   s16_done_*.txt / s17_done_*.txt は python が終了コード 0 で抜けた後に
   シェルが書く。sl_metrics_v3_*.json は検証のたびに書かれるので使わない。

【再開が安全な理由】stage16_pilot2.sh も stage17_repetition.sh も、
done マーカのある tag を飛ばす。さらに supervised_trainer.py は
sl_train_state_<tag>.pth があれば自動でその step から再開する。
だから同じスクリプトをもう一度起動するだけでよく、二重に学習は進まない。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

import psutil

# 【必須 2026-08-31】この端末の既定エンコーディングは GBK で、日本語の
# 「・」や「★」を print した時点で UnicodeEncodeError を投げる。
# 見張りは detach して 22 時間走るので、これを入れないと
# **最初のログ 1 行目で見張りだけが静かに死ぬ**。
# 実際、この対策を入れる前のテストで同じ例外が出た。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = r"C:\Users\57680\mahjong-ai-assistant"

# 生きていれば「連鎖は動いている」と見なすプロセスの目印。
# argv ではなくここに持つので、自分のコマンドラインには現れない。
MARKS = (
    "stage16_pilot2.sh",
    "stage17_chain.sh",
    "stage17_repetition.sh",
    "stage18_retrain.sh",
    "supervised_trainer.py",
    "compare_checkpoints.py",
)

S16_TAGS = ("base", "full", "spat")
S17_TAGS = ("rep_small", "rep_big")
S18_TAG = "v4"
LOGS = ([f"s16_{t}.log" for t in S16_TAGS] + [f"s17_{t}.log" for t in S17_TAGS]
        + [f"s18_{S18_TAG}.log"])

MAX_RESTARTS = 5
STALL_MINUTES = 25


def log(msg: str) -> None:
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join(ROOT, "watchdog.log"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def alive_marks() -> tuple[list[str], bool]:
    """(生きている目印, 確認そのものが成功したか) を返す。

    3 状態を区別する: 生きている / いない / 確認できなかった。
    確認が壊れたときに「いない」と答えてしまうのが、過去に事故を起こした形。
    """
    try:
        me = psutil.Process()
        safe = {me.pid} | {p.pid for p in me.parents()}
    except Exception as exc:
        log(f"★ 自分のプロセス情報が取れない ({type(exc).__name__})。判断を保留する")
        return [], False

    found, scanned = [], 0
    for p in psutil.process_iter(["cmdline"]):
        try:
            if p.pid in safe:
                continue
            scanned += 1
            cl = p.info["cmdline"] or []
            for m in MARKS:
                if m not in found and any(m in c for c in cl):
                    found.append(m)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if scanned == 0:
        # プロセスを 1 つも見られなかった = 走査が壊れている。「いない」ではない。
        log("★ プロセスを 1 つも走査できなかった。確認が壊れていると見て何もしない")
        return [], False
    return found, True


def done(marker: str) -> bool:
    return os.path.exists(os.path.join(ROOT, marker))


def s16_done() -> bool:
    return all(done(f"s16_done_{t}.txt") for t in S16_TAGS)


def s17_done() -> bool:
    if not all(done(f"s17_done_{t}.txt") for t in S17_TAGS):
        return False
    # 突き合わせまで終わって初めて完了。判定行が出ているかで見る。
    p = os.path.join(ROOT, "s17_compare.log")
    if not os.path.exists(p):
        return False
    try:
        with open(p, encoding="utf-8", errors="replace") as fh:
            return "【判定" in fh.read()
    except OSError:
        return False


def s18_done() -> bool:
    """再学習 (約 152 時間) が終わったか。

    印は python が終了コード 0 で抜けた後にシェルが書く s18_done_v4.txt。
    sl_baseline_frozen_v4.pth の存在では駄目 — **検証のたびに書かれる**ので、
    走り始めて最初の検証を過ぎた時点で存在してしまう (CLAUDE.md 第五条)。
    """
    return done(f"s18_done_{S18_TAG}.txt")


def newest_log_mtime() -> float:
    ts = [os.path.getmtime(os.path.join(ROOT, f))
          for f in LOGS if os.path.exists(os.path.join(ROOT, f))]
    return max(ts) if ts else 0.0


def launch(script: str, out: str) -> None:
    log(f"  -> {script} を起動する (出力 {out})")
    with open(os.path.join(ROOT, out), "a", encoding="utf-8") as fh:
        fh.write(f"\n=== watchdog による再開 {datetime.now():%m-%d %H:%M:%S} ===\n")
        fh.flush()
        subprocess.Popen(
            ["C:/Git/usr/bin/bash.exe", script],
            cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=300)
    cli = ap.parse_args()

    log("=" * 66)
    log(f"見張り開始 (間隔 {cli.interval} 秒 / 再開は最大 {MAX_RESTARTS} 回)")
    restarts = 0
    last_mtime, last_change = newest_log_mtime(), time.time()
    warned_stall = False

    while True:
        # 【人が意図して止めたときは、起こさない 2026-09-01】
        # 利用者が「電脳を使いたい」と言って sl_stop.flag で学習を止めたとき、
        # 見張りは「プロセスが消えた = 落ちた」と読んで 5 分以内に再開させてしまう。
        # 実際そうなるので、あの時は見張りを kill して回避した。
        # この印を見れば、一時停止が 1 手で済む。
        if os.path.exists(os.path.join(ROOT, "watchdog_stop.flag")):
            log("watchdog_stop.flag があるので見張りを終える (学習は再開させない)")
            try:
                os.remove(os.path.join(ROOT, "watchdog_stop.flag"))
                log("  (watchdog_stop.flag は消しました)")
            except OSError:
                log("  ★ watchdog_stop.flag を消せませんでした。手で消してください")
            return

        if s18_done():
            log("第十八段 (再学習) まで完了を確認。見張りを終える")
            return

        marks, ok = alive_marks()
        if not ok:
            time.sleep(cli.interval)
            continue

        # --- 進捗が進んでいるか (生きていても止まっていることがある) ---
        mt = newest_log_mtime()
        if mt > last_mtime:
            last_mtime, last_change, warned_stall = mt, time.time(), False
        stalled_min = (time.time() - last_change) / 60

        if marks:
            state = f"生存 {'+'.join(marks)}"
            if stalled_min > STALL_MINUTES and not warned_stall:
                log(f"★ ログが {stalled_min:.0f} 分更新されていない ({state})。"
                    "**殺さない**。人間の判断に残す")
                warned_stall = True
            else:
                log(f"{state} / 最終更新 {stalled_min:.0f} 分前 / "
                    f"16:{'完' if s16_done() else '未'} "
                    f"17:{'完' if s17_done() else '未'} 18:未")
            time.sleep(cli.interval)
            continue

        # --- 何も生きていない。本当に終わっているのか、落ちたのか ---
        if s16_done() and s17_done() and s18_done():
            log("全部完了している")
            return
        if restarts >= MAX_RESTARTS:
            log(f"★ 再開回数が上限 {MAX_RESTARTS} に達した。これ以上は自動で触らない")
            return

        restarts += 1
        log(f"★ 連鎖のプロセスが 1 つも無く、まだ終わっていない "
            f"(再開 {restarts}/{MAX_RESTARTS} 回目)")
        for t in S16_TAGS:
            log(f"    s16 {t}: {'完了' if done(f's16_done_{t}.txt') else '未完'}")
        for t in S17_TAGS:
            log(f"    s17 {t}: {'完了' if done(f's17_done_{t}.txt') else '未完'}")
        log(f"    s18 {S18_TAG}: {'完了' if s18_done() else '未完'}")

        if not s16_done():
            launch("stage16_pilot2.sh", "stage16_pilot2.log")
            time.sleep(20)
            marks2, ok2 = alive_marks()
            if ok2 and "stage17_chain.sh" not in marks2:
                launch("stage17_chain.sh", "stage17_chain.log")
        elif not s17_done():
            launch("stage17_repetition.sh", "stage17_repetition.log")
        else:
            # 再学習は sl_train_state_v4.pth から自動で続く。同じ起動でよい。
            launch("stage18_retrain.sh", "stage18_retrain.log")

        time.sleep(cli.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("見張りを手で止めた")
        sys.exit(0)
