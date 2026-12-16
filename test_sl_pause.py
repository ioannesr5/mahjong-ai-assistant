"""SL 学習に CTRL_BREAK_EVENT を送り、保存して綺麗に終わるかを確かめる。

【なぜ SIGBREAK で試すか】Windows では CTRL_C_EVENT を特定のプロセスにだけ
送れない (同じコンソールを共有する全プロセスに飛ぶので、この検証スクリプト自身も
死ぬ)。CTRL_BREAK_EVENT は CREATE_NEW_PROCESS_GROUP で起動した子に対して
プロセスグループ指定で送れる。学習側は SIGINT と SIGBREAK を同じ処理に
繋いであるので、SIGBREAK が通れば Ctrl+C も同じ経路を通る。
"""
import os
import signal
import subprocess
import sys
import time

REPO = "C:/Users/57680/mahjong-ai-assistant"
STATE = os.path.join(REPO, "sl_train_state_pausetest.pth")

def main() -> int:
    before = None
    if os.path.exists(STATE):
        import torch
        before = int(torch.load(STATE, map_location="cpu", weights_only=False)["step"])
    print(f"送信前の step: {before}")

    cmd = [os.path.join(REPO, ".venv/Scripts/python.exe"), "-u", "supervised_trainer.py",
           "--tag", "pausetest", "--num-workers", "2", "--batch-size", "64",
           "--val-interval", "100000", "--max-steps", "100000",
           "--stop-file", "sl_stop_test.flag", "--ckpt-minutes", "0"]
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)

    print("60 秒走らせてから CTRL_BREAK_EVENT を送る…")
    time.sleep(60)
    p.send_signal(signal.CTRL_BREAK_EVENT)
    print("送った。綺麗に終わるのを待つ (最大 120 秒)")

    try:
        out = p.communicate(timeout=120)[0]
    except subprocess.TimeoutExpired:
        p.kill()
        print("★ 120 秒経っても終わらなかった")
        return 1

    lines = [l for l in out.splitlines()
             if any(k in l for k in ("Pause]", "Resume]", "停止", "受け取"))]
    print("--- 関係する出力 ---")
    for l in lines:
        print("   ", l)

    ok = True
    if "SIGBREAK を受け取りました" not in out:
        print("★ 信号を受け取った形跡が無い"); ok = False
    if "保存して停止します" not in out:
        print("★ 保存して停止したという出力が無い"); ok = False
    if p.returncode != 3:
        print(f"★ 終了コードが {p.returncode} (3 であるべき)"); ok = False

    import torch
    after = int(torch.load(STATE, map_location="cpu", weights_only=False)["step"])
    print(f"送信後の step: {after}")
    if before is not None and after <= before:
        print(f"★ step が進んでいない ({before} -> {after})"); ok = False

    print("=== 結果:", "通った" if ok else "★ 落ちた", "===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
