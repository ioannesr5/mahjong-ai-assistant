"""目印に一致するプロセスが生きているかを返す。生きていれば 0、いなければ 1。

【なぜ要るか 2026-08-31】連鎖スクリプトで `pgrep -f xxx` を使っていたが、
**この環境の git-bash に pgrep は無い**。存在しないコマンドは 127 を返すので、
`if ! pgrep ...; then 死んだとみなす` は
「コマンドが無い」を「条件が偽」と取り違える。

実害が出た: 2026-08-31 22:55 に第十三段の待ち受けが
「★ 連鎖が消えた」と誤報し、それを信じて自分でキャッシュ処理を止めてしまった。
実際にはプロセスは生きていた (直後の rm が "Device or resource busy" で失敗した)。

**エラーで落ちた検査は、条件が偽だったのとは違う。**
ここでは自分自身とその祖先を除いて数えるので、
呼び出し側のコマンドラインに目印が入っていても自分を数えない
(stall_watchdog で同じ罠を踏んでいる)。

usage: python proc_alive.py <目印>   # 終了コード 0=生存 / 1=不在
"""

from __future__ import annotations

import sys

import psutil


def alive(pattern: str) -> int:
    """1=生存 / 0=不在 / 2=プロセス一覧の取得失敗。"""
    try:
        me = psutil.Process()
        safe = {me.pid} | {p.pid for p in me.parents()}
        scanned = 0
        for p in psutil.process_iter(["cmdline"]):
            try:
                if p.pid in safe:
                    continue
                cl = p.info["cmdline"]
                scanned += 1
                if any(pattern in c for c in (cl or [])):
                    return 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return 0 if scanned > 0 else 2
    except Exception:
        return 2


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python proc_alive.py <目印>", file=sys.stderr)
        sys.exit(2)          # 使い方の誤りは 0/1 とは別の値にする
    rc = alive(sys.argv[1])
    if rc == 1:
        sys.exit(0)
    if rc == 0:
        sys.exit(1)
    sys.exit(2)
