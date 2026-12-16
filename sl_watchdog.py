"""
SL 学習の見張り番 (unattended な長時間学習のための自動再起動)

【なぜ必要か】
このプロジェクトの SL は 2.5 億サンプル = 60 時間規模で、その間に落ちうる:
  * VRAM 不足 (実際に、並行して PPO を起動したせいで OOM で落ちた)
  * DirectML の一時的な失敗
  * OS の再起動やドライバのリセット
supervised_trainer.py は検証のたびに sl_train_state.pth を原子的に保存するので、
落ちても最大 val-interval ぶん (既定 2000 ステップ ≈ 18 分) しか失われない。
落ちたことに人が気づくまでの時間のほうがずっと大きな損失になる。

【安全側の設計】
  * 目標ステップに達したら止める (無限に回さない)
  * 再起動回数に上限を設ける。上限に達したら諦めて理由を残す
    (同じ理由で何度も落ちるなら、再起動ではなく人が直すべき問題)
  * 「進捗していない」場合も止める。再起動直後に毎回落ちるループを防ぐ
  * 何が起きたかは必ず sl_watchdog.log に残す

usage:
    python sl_watchdog.py --target-step 100000
    python sl_watchdog.py --target-step 413054 --max-restarts 10
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime

import psutil

HISTORY = "sl_history.csv"
STATE = "sl_train_state.pth"
LOG = "sl_watchdog.log"
def _interpreter() -> str:
    """学習を起こすのに使う実行ファイル。**pythonw.exe を優先する。**

    【なぜ python.exe ではいけないか — 2026-08-24 に実測で判明】
    python.exe はコンソールサブシステムの実行ファイルなので、
    **DETACHED_PROCESS を指定してもコンソールが付く**。実測:

        起動の仕方                 子孫にぶら下がる conhost.exe
        真の解釈器 python.exe                1
        venv の stub python.exe              1
        pythonw.exe                          0

    コンソールが付いていると CTRL_CLOSE_EVENT が届く。つまり
    **利用者が無関係な PowerShell の窓を閉じただけで学習が死ぬ**。
    そのとき出る終了コードが 0xC000013A で、本日 07:44〜07:47 に
    4 連続で死んだのはこれだった (利用者が手で窓を 1 つ閉じたと証言)。

    pythonw.exe は GUI サブシステムなのでコンソールを一切持たない。
    持たなければコンソールの制御イベントは原理的に届かない。
    stdout/stderr はファイルに向けているので出力は失われない
    (tqdm が stderr に書く進捗も含めて実測で確認済み)。

    CREATE_NEW_PROCESS_GROUP と CREATE_BREAKAWAY_FROM_JOB は引き続き付ける。
    別の経路 (Ctrl+C の伝播、Job の終了) を塞ぐもので、互いに代わりにならない。
    """
    w = os.path.join(".venv", "Scripts", "pythonw.exe")
    return w if os.path.exists(w) else os.path.join(".venv", "Scripts", "python.exe")


PY = _interpreter()

TRAIN_ARGS = [
    "supervised_trainer.py", "--data", "data_v4",
    # 【修正】num-workers を 8 -> 4 に下げた。
    # 2026-08-23、step 100,000 からの再開時に 6 連続でクラッシュした。
    # 真因はメモリ不足ではなく (空き 9GB、ページファイルは 36GB 中 147MB しか使用せず、
    # ディスクも 716GB 空き)、Windows の共有メモリ機構の失敗:
    #   RuntimeError: Couldn't open shared event: <torch_..._event>, error code: <2>
    #   (= ERROR_FILE_NOT_FOUND。worker が作った名前付き共有オブジェクトを
    #      親プロセスが開けない)
    # クラッシュと再起動を繰り返すと名前付きオブジェクトの残骸が溜まる。
    # worker を減らせば生成される名前付きオブジェクトも減り、発生確率が下がる。
    # 速度への影響: 実測 913 samples/s は GPU 側が律速なので軽微なはず。
    "--batch-size", "512", "--accumulation-steps", "4", "--num-workers", "4",
    # 【再修正 2026-08-24 夜】検証間隔を 1000 -> 2000 に戻した。
    #
    # 1000 に縮めたのは「クラッシュが 45 分おきに起きるので、保存頻度を上げて
    # 失う進捗を減らす」ためだった。その前提が崩れた —— クラッシュの真因は
    # python.exe がコンソールを持つことで、pythonw に替えてから 13 時間
    # 無停止で走っている。頻繁に保存する理由が無くなった。
    #
    # 一方で代償は実測で判明した。進捗バーを 10 秒ごとに 13 分間サンプリングし、
    # バッチ 63,999 -> 64,000 (まさに検証の境目) で **152 秒** 止まることを確認した。
    #   訓練中の瞬間速度 1.32 it/s、区間全体の平均 1.08 it/s
    #   1000 ステップの周期 = 訓練 758 秒 + 検証 152 秒 = 910 秒 (検証が 16.7%)
    # 検証はたった 78 バッチ (40,000 サンプル) で逆伝播も無いのに、
    # 訓練の 78 バッチ (59 秒) より遥かに遅い。下の val_loader が
    # num_workers=0 で、主プロセス 1 本で読んでいるため。
    #
    # 2000 に戻すと周期あたりの検証の比率が 16.7% -> 9.1% になり、
    # 【差し戻し 2026-08-25】2000 -> 1000 に戻した。
    # 検証コストは 9.2% -> 18.9% に増えるが、それより重い問題があった:
    # スケジューラは「検証何回目か」で進むので、val-interval を動かすと
    #   cycles = (len(train_loader) * epochs) // val_interval
    # が作り直され、T_max が 393 -> 196 に半減する。しかも
    # _LRScheduler.state_dict() は __dict__ を丸ごと保存するため、
    # 再開時に古い T_max が復元されて新しい値を上書きする。
    # 結果、step 276,000 (進捗 66.8%) の時点で余弦が 91% まで進み、
    # LR が本来の 2.8e-05 に対し 2.8e-06 と 10 倍早く減衰していた。
    # 収束速度は実測で 3 倍遅くなっていた (3.4e-7/step -> 1.2e-7/step)。
    # チェックポイント側のスケジューラ状態も同時に直してある。
    "--val-interval", "1000", "--val-samples", "40000",
    # patience の単位は「検証何回ぶん」なので、val-interval を動かしたら
    # 必ず同じ倍率で動かすこと。動かし忘れると早期終了の猶予が黙って変わる
    # (実際 val-interval を 2000 -> 1000 にしたとき patience を据え置いてしまい、
    #  猶予が 40,000 -> 20,000 ステップに半減していた。3/20 まで進んで気付いた)。
    # 今回 val-interval を 2000 -> 1000 に戻したので patience も 20 -> 40。
    # 猶予は 40,000 ステップのままで、当初の設計と等価。
    "--max-samples", "250000000", "--patience", "40", "--lr", "1e-4",
]


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def current_step() -> int:
    """履歴 CSV の最終行のステップ数。まだ 1 回も検証していなければ 0。"""
    if not os.path.exists(HISTORY):
        return 0
    try:
        with open(HISTORY, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        return int(rows[-1]["step"]) if rows else 0
    except (OSError, KeyError, ValueError, IndexError):
        return 0


def trainer_pids() -> list[int] | None:
    """supervised_trainer を実行中のプロセス (worker は除く)。

    問い合わせ自体に失敗したときは None を返す。空リスト (= 本当に居ない) と
    区別できないと、一時的な失敗で走行中の学習の隣にもう一つ起動してしまう。

    【修正 2026-08-23】以前は PowerShell (Get-CimInstance) を呼んでいた。
    これを poll-seconds=120 ごとに実行するため、2 分おきにコンソール窓が
    画面に閃いていた。CREATE_NO_WINDOW を付けても、Windows はコンソール自体
    (conhost.exe) は作るので、根本的にはプロセスを起こさないほうがよい。
    psutil は既に入っている (7.2.2) ので、子プロセスを一切作らずに済む。
    速い・窓が出ない・PowerShell の起動失敗という失敗要因が消える、の三つ得。
    """
    try:
        pids = []
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                info = proc.info
                if "python" not in (info.get("name") or "").lower():
                    continue
                cmd = " ".join(info.get("cmdline") or ())
                # spawn_main は DataLoader の worker。親だけを数えたい。
                if "supervised_trainer" in cmd and "spawn_main" not in cmd:
                    pids.append(proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue          # 列挙中に消えたプロセスは無視してよい
        return pids
    except Exception:
        # 「居ない」と「分からない」を区別する。ここで [] を返していた頃は、
        # 問い合わせが一時的に失敗しただけで「学習プロセスが消えた」と誤判定し、
        # 走っている学習の隣にもう一つ起動する危険があった。
        return None


#: 直近に起動した学習プロセス。終了コードを読むためだけに保持する。
_last_proc: subprocess.Popen | None = None


def exit_code_note() -> str:
    """前回の学習プロセスがどう終わったかを人間に読める形で返す。

    【なぜ必要か】本日 13 回落ちているが、Python の traceback も、
    Windows エラー報告 (WER) も、ドライバの TDR も、どこにも何も出ない。
    残っていない以上、終了コードそのものを見るしかない。
      0          : 正常終了したことになっている (= 誰かが正常に止めた)
      1          : Python が例外で終わった
      0xC0000005 : アクセス違反 (ネイティブ側の異常。DirectML が怪しい)
      0xC000013A : Ctrl+C 相当
      それ以外   : TerminateProcess で外から殺された可能性
    """
    if _last_proc is None:
        return "(まだ起動していない)"
    rc = _last_proc.poll()
    if rc is None:
        return "(まだ生きている?)"
    # Windows の終了コードは符号なし 32bit で見ないと意味が読めない
    return f"終了コード {rc} (0x{rc & 0xFFFFFFFF:08X})"


def should_reset_restarts(last_restart_time: float | None, now: float,
                          window: float) -> bool:
    """前回の再起動から window 秒より長く保ったなら、数え直してよい。

    初回 (last_restart_time が None) は数え直す対象が無いので False。
    「毎分死ぬ」場合は窓の中で積み上がって上限に達する — これは本当に
    人が直すべき状態なので、そうであってほしい。
    """
    return last_restart_time is not None and now - last_restart_time > window


def start_trainer() -> None:
    global _last_proc
    # 【修正 2026-08-23】ログの世代交代で見張り番ごと死んでいた。
    #   PermissionError: [WinError 32] 別のプロセスが使用中です
    # 直前に殺した学習プロセス (と DataLoader worker) がまだハンドルを
    # 手放していないと os.replace は失敗する。Windows では珍しくない。
    # ログを回せないのは些細な不都合であって、監視を放棄する理由にはならない。
    for name in ("sl_train.log", "sl_train.err"):
        if not os.path.exists(name):
            continue
        for attempt in range(5):
            try:
                os.replace(name, f"{name}.prev")
                break
            except OSError:
                if attempt == 4:
                    log(f"{name} を .prev に退避できませんでした。上書きして続けます")
                else:
                    time.sleep(1.0)
    # 【修正 2026-08-24】見張り番を Stop-Process で止めたら学習も一緒に消えた。
    # Stop-Process は単一プロセスしか終了させないので、これは親子関係ではなく
    # Windows の Job Object による巻き添え。見張り番は Claude Code の
    # セッションから起動されるので、そのセッションの Job に入っており、
    # 学習プロセスもそれを継承してしまう。
    # CREATE_NEW_PROCESS_GROUP は Ctrl+C を防ぐだけで Job 終了は防げない。
    #
    # CREATE_BREAKAWAY_FROM_JOB を付けると Job から抜けられる。ただし Job 側が
    # JOB_OBJECT_LIMIT_BREAKAWAY_OK を許していないと CreateProcess が失敗するので、
    # 失敗したら付けずにやり直す。「独立できれば嬉しいが、駄目でも学習は始める」。
    # 【既知の挙動 — 起動直後の 1 回だけは道連れになる】
    # 見張り番を Start-Process で起こしたあと、その PowerShell 呼び出しが
    # まだ生きているあいだに立ち上げた学習は、呼び出しが終わる瞬間に
    # 0xC000013A で一緒に死ぬ。実測 2026-08-24 00:41:49 起動 -> 00:42:49 死亡。
    # 呼び出しが終わったあとに見張り番が自力で立て直した 2 個目は安定する
    # (同 00:42:49 起動、その後こちらが pytest や git を何度も回しても生存)。
    # つまり「起動時に再起動が 1 回余分に出る」のは想定内で、異常ではない。
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    base_flags = (getattr(subprocess, "DETACHED_PROCESS", 0)
                  | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    for flags, note in ((base_flags | breakaway, "Job から独立"),
                        (base_flags, "Job 内 (breakaway 不可)")):
        try:
            _spawn_trainer(flags)
            log(f"学習を起動しました ({note})")
            return
        except OSError as exc:
            if flags == base_flags:
                raise                       # 最後の手段も駄目なら諦める
            log(f"CREATE_BREAKAWAY_FROM_JOB が使えません ({exc.__class__.__name__})。"
                " Job 内で起動します")


def _spawn_trainer(flags: int) -> None:
    global _last_proc
    with open("sl_train.log", "w", encoding="utf-8") as out, \
            open("sl_train.err", "w", encoding="utf-8") as err:
        _last_proc = subprocess.Popen(
            # -u = 出力をバッファしない。stdout がファイルなので Python は
            # 既定でブロックバッファし、落ちるとバッファごと消えてしまう。
            [PY, "-u", *TRAIN_ARGS], stdout=out, stderr=err,
            # 【真因 2026-08-23】本日 14 回落ちた原因はこれだった。
            # 終了コードが 0xC000013A (STATUS_CONTROL_C_EXIT) = コンソールの
            # 制御イベント (Ctrl+C / Ctrl+Break) による終了。
            # traceback も WER イベントも TDR も出ないのは、異常終了ではなく
            # OS による意図的な終了だから。err に出ていた
            #   EOFError: Ran out of input (reduction.pickle.load)
            # は親を殺された DataLoader worker の断末魔で、原因ではなく結果。
            #
            # 見張り番は Claude Code の bash セッションから起動されるため、
            # その bash とコンソールを共有してしまう。bash 側の終了や
            # バックグラウンドジョブの片付けで Ctrl+Break がプロセスグループ全体に
            # 伝播し、学習まで巻き添えで死んでいた。
            #
            # CREATE_NEW_PROCESS_GROUP を付けると新しいプロセスグループの
            # 長になるので、親のグループ宛の Ctrl+C / Ctrl+Break は届かなくなる。
            # DETACHED_PROCESS とは併用してよい (排他なのは
            # DETACHED_PROCESS と CREATE_NEW_CONSOLE / CREATE_NO_WINDOW の組)。
            # 実際のフラグの決め方は呼び出し元 start_trainer() を参照。
            creationflags=flags,
        )


def tail_error(limit: int = 3) -> str:
    if not os.path.exists("sl_train.err"):
        return "(sl_train.err なし)"
    with open("sl_train.err", encoding="utf-8", errors="replace") as fh:
        lines = [ln.strip() for ln in fh.read().replace("\r", "\n").splitlines()
                 if ln.strip() and not ln.startswith("Epoch [")]
    return " | ".join(lines[-limit:]) if lines else "(エラー行なし)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-step", type=int, default=100_000,
                    help="このステップに達したら見張りを終える")
    ap.add_argument("--max-restarts", type=int, default=5,
                    help="この回数を超えて落ちたら諦める (同じ理由で落ち続けるなら人が直すべき)")
    ap.add_argument("--poll-seconds", type=int, default=120)
    ap.add_argument("--restart-window", type=int, default=1800,
                    help="この秒数だけ無事に走ったら再起動回数を 0 に戻す "
                         "(一過性の巻き添えで上限を食い潰さないため)")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    log(f"見張り開始 目標 step={args.target_step:,} 再起動上限={args.max_restarts}")
    restarts = 0
    last_restart_time: float | None = None
    last_progress_step = current_step()
    last_progress_time = time.time()

    while True:
        step = current_step()
        if step > last_progress_step:
            last_progress_step, last_progress_time = step, time.time()

        if step >= args.target_step:
            log(f"目標に到達しました (step={step:,})。見張りを終了します")
            return 0

        pids = trainer_pids()
        if pids is None:
            # 状態が分からないときは何もしない。次の巡回で見直す。
            log("プロセス一覧の取得に失敗しました。今回は何もしません")
            time.sleep(args.poll_seconds)
            continue

        if not pids:
            # 【追加 2026-08-26】終了コード 0 は「Python が最後まで走り切った」の意味。
            #
            # step だけを見ていると完走を検出できない。総ステップ 413,054 に対し
            # 最後の検証点は 413,000 で、CSV から読める step は必ず target を
            # わずかに下回る。そのため `step >= target_step` は永久に成立せず、
            # 完走した学習を「消えた」と誤判定して再起動してしまう。
            # 再起動された側は start_epoch == epochs なのでエポックループを
            # 一度も回さず、後始末だけして再び 0 で終わる。つまり無限ループ。
            # 2026-08-26 20:54 に実際に起きた。
            #
            # 早期終了で止まった場合も終了コードは 0 なので、同じ扱いでよい。
            # 異常終了は 0 以外 (0xC000013A / 0xC0000409 / 1) なので区別できる。
            if _last_proc is not None and _last_proc.poll() == 0:
                log(f"学習プロセスが終了コード 0 で終わりました (step={step:,})。"
                    " 正常完了とみなして見張りを終了します")
                return 0
            if _last_proc is not None and _last_proc.poll() == 3:
                log(f"学習プロセスが終了コード 3 で一時停止しました (step={step:,})。"
                    " 意図的な停止なので再起動せずに見張りを終了します")
                return 3
            if restarts >= args.max_restarts:
                log(f"再起動上限 {args.max_restarts} に達しました。停止します。"
                    f" 直近のエラー: {tail_error()}")
                return 1
            if not os.path.exists(STATE):
                log("再開用の状態ファイルが無いので、勝手に最初から始めません。停止します")
                return 1
            # 【修正 2026-08-24】長く安定していたら再起動回数を 0 に戻す。
            #
            # 以前は単調増加だったので、稀に起きる短い連続死が積み上がって
            # 上限を食い潰した。実例: 01:59 に起動したものが 5 時間 45 分
            # 無事に走ったあと、07:44〜07:47 の 4 分間だけ毎分 1 回死に、
            # そのあとまた安定した (退出コードは全て 0xC000013A)。
            # この 4 回は「壊れている」ではなく一過性の巻き添えなのに、
            # 数え続けると学習が終わる前に上限に達してしまう。
            # 残り 55 時間に対し、こういう波が 1 日 2〜3 回来れば 30 回は保たない。
            #
            # 区別の仕方: 「毎分死ぬ」なら窓の中で積み上がって上限に達する
            # (これは本当に人が直すべき状態)。一方、間隔が空いていれば
            # それは一過性なので数え直してよい。systemd の
            # StartLimitIntervalSec と同じ考え方。
            now = time.time()
            if should_reset_restarts(last_restart_time, now, args.restart_window):
                log(f"前回の再起動から {(now - last_restart_time)/60:.0f} 分は安定して"
                    f"いたので、再起動回数 {restarts} を 0 に戻します")
                restarts = 0
            last_restart_time = now

            restarts += 1
            log(f"学習プロセスが消えています (step={step:,})。"
                f" 再起動 {restarts}/{args.max_restarts}。"
                f" 前回: {exit_code_note()}。直近のエラー: {tail_error()}")
            start_trainer()
            time.sleep(60)  # 起動待ち
            continue

        # プロセスは居るのに全く進まない場合 (ハング) も止める。
        #
        # 【修正 2026-08-23】step の比較だけでは駄目。重みを step 102,000 に
        # 差し戻したので、履歴 CSV は 105,000 の次に 103,000 が来る (非単調)。
        # 「前より大きいか」だけを見ていると 106,000 に届くまで前進と認識できず、
        # 健全に走っている学習を「ハング」と誤判定して見張りを畳んでしまう。
        # チェックポイントの更新時刻のほうが「最後に前進した時刻」の直接的な
        # 証拠なので、両者の新しいほうを使う。
        try:
            ckpt_mtime = os.path.getmtime(STATE) if os.path.exists(STATE) else 0.0
        except OSError:
            ckpt_mtime = 0.0
        stalled_hours = (time.time() - max(last_progress_time, ckpt_mtime)) / 3600
        if stalled_hours > 2.0:
            log(f"{stalled_hours:.1f} 時間 step が進んでいません (step={step:,})。"
                " ハングの可能性があるので見張りを終了します (プロセスは触りません)")
            return 1

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
