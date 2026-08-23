"""見張り番の再起動回数の数え方。

ここを間違えると、学習が終わる前に見張り番が諦めてしまう (数え過ぎ) か、
本当に壊れているのに無限に再起動し続ける (数えなさ過ぎ) かのどちらかになる。
両側を確かめる。
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sl_watchdog import should_reset_restarts  # noqa: E402

WINDOW = 1800.0  # 30 分


def test_first_restart_has_nothing_to_reset():
    assert should_reset_restarts(None, 1000.0, WINDOW) is False


def test_rapid_restarts_keep_counting():
    """毎分死ぬなら数え続ける。これは本当に人が直すべき状態。"""
    now = 10_000.0
    assert should_reset_restarts(now - 60, now, WINDOW) is False
    assert should_reset_restarts(now - 600, now, WINDOW) is False


def test_long_stable_run_resets():
    """長く保ったあとの死は一過性とみなして数え直す。"""
    now = 10_000.0
    assert should_reset_restarts(now - 1801, now, WINDOW) is True
    assert should_reset_restarts(now - 3600 * 5, now, WINDOW) is True


def test_boundary_is_strict():
    now = 10_000.0
    assert should_reset_restarts(now - WINDOW, now, WINDOW) is False
    assert should_reset_restarts(now - WINDOW - 0.001, now, WINDOW) is True


def test_real_incident_would_not_exhaust_budget():
    """2026-08-24 に実際に起きた波を再現する。

    01:59 起動 -> 5 時間 45 分無事 -> 07:44〜07:47 に毎分 1 回 4 連続 -> また安定。
    旧実装 (単調増加) ではこの波が来るたびに 4 ずつ積み上がり、
    1 日 2〜3 回で 30 回の枠を使い切ってしまう。
    新実装では波と波のあいだが空いているので数え直され、枠は減らない。
    """
    max_restarts = 30
    t = 0.0
    restarts = 0
    last = None
    peak = 0
    for _wave in range(6):            # 波を 6 回 (2 日ぶん強)
        t += 3600 * 5.75              # 5 時間 45 分は無事に走る
        for _ in range(4):            # そのあと 4 分間、毎分 1 回死ぬ
            if should_reset_restarts(last, t, WINDOW):
                restarts = 0
            last = t
            restarts += 1
            peak = max(peak, restarts)
            t += 60
    assert peak == 4, f"波の中での最大は 4 のはず: {peak}"
    assert peak < max_restarts, "上限を食い潰していない"


def test_genuine_crash_loop_still_hits_the_limit():
    """本当に壊れている (ずっと毎分死ぬ) ときは、ちゃんと上限に達すること。

    数え直しを入れたせいで無限に再起動し続けるようになっては困る。
    """
    max_restarts = 30
    t = 0.0
    restarts = 0
    last = None
    for _ in range(200):
        if should_reset_restarts(last, t, WINDOW):
            restarts = 0
        last = t
        restarts += 1
        if restarts >= max_restarts:
            break
        t += 60                        # 毎分死に続ける
    assert restarts >= max_restarts, "壊れているのに上限に達しなかった"
