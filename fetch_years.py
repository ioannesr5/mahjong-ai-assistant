"""第二十九章 第 7 項: 年を追加して牌譜を増やす。

【なぜ 2019 以降だけか 2026-08-31】
v2.0.0 の資産には 2009〜2026 が揃っている。だが古い年ほど
ルール運用も打ち筋の流行も違い、模倣の対象としての一貫性が落ちる。
現行データは 2024 のみ (184,425 半荘 / 105.7M サンプル)。
2019〜2023 を足すと約 6 倍になる見込み。

【時間予算との関係】学習の予算は **サンプル数** (--max-samples 2.5 億) で
決まっており、年を足しても 1 ステップの重さは変わらない。
変わるのは「同じサンプルを何周見るか」で、現状 2.4 周が 0.4 周になる。
欠適合の側にいる (第二十九章) ので、周回より種類のほうが効くはず。
**ただしこれは未測定の見立てである。** 再構築後に一度、
同じサンプル予算で新旧のデータを比べて確かめること。

【展開先】data/logs/<年>_mjai/ に揃える。data_builder は
data/logs/**/*.mjson を再帰で拾うので、置くだけで対象に入る。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile

import requests

BASE = ("https://github.com/NikkeTryHard/tenhou-to-mjai/releases/download/v2.0.0/{year}.zip")
LOGS_DIR = os.path.join("data", "logs")


def download(url: str, dest: str) -> bool:
    if os.path.exists(dest):
        print(f"  [スキップ] {dest} は既にある")
        return True
    tmp = dest + ".part"
    try:
        with requests.get(url, stream=True, timeout=60,
                          headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            got, t0, last = 0, time.time(), 0.0
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
                    got += len(chunk)
                    now = time.time()
                    if now - last > 10:
                        last = now
                        mb = got / 1e6
                        rate = mb / max(now - t0, 1e-9)
                        pct = f"{got/total:.1%}" if total else "?"
                        print(f"    {mb:,.0f} MB ({pct}) {rate:.1f} MB/s", flush=True)
        os.replace(tmp, dest)
        return True
    except Exception as exc:
        print(f"  ★ {url} の取得に失敗: {type(exc).__name__}: {exc}")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2019,2020,2021,2022,2023")
    ap.add_argument("--keep-zip", action="store_true",
                    help="展開後も zip を残す (既定は消してディスクを空ける)")
    cli = ap.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)
    years = [y.strip() for y in cli.years.split(",") if y.strip()]
    ok = []
    for y in years:
        out_dir = os.path.join(LOGS_DIR, f"{y}_mjai")
        if os.path.isdir(out_dir) and os.listdir(out_dir):
            print(f"[{y}] 展開済み。飛ばす")
            ok.append(y)
            continue
        zip_path = os.path.join(LOGS_DIR, f"houou_{y}_mjai.zip")
        print(f"[{y}] 取得中 {BASE.format(year=y)}")
        if not download(BASE.format(year=y), zip_path):
            continue
        print(f"[{y}] 展開中 -> {out_dir}")
        os.makedirs(out_dir, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(out_dir)
        except Exception as exc:
            print(f"  ★ 展開に失敗: {type(exc).__name__}: {exc}")
            continue
        if not cli.keep_zip:
            os.remove(zip_path)
        n = sum(len(f) for _, _, f in os.walk(out_dir))
        print(f"[{y}] 完了 / ファイル {n:,} 個")
        ok.append(y)

    print()
    print(f"取得できた年: {', '.join(ok) if ok else '(なし)'}")
    total = 0
    for d in sorted(os.listdir(LOGS_DIR)):
        p = os.path.join(LOGS_DIR, d)
        if os.path.isdir(p):
            n = sum(len(f) for _, _, f in os.walk(p))
            total += n
            print(f"  {d:16s} {n:>9,} 個")
    print(f"  {'合計':16s} {total:>9,} 個")
    sys.exit(0 if len(ok) == len(years) else 1)


if __name__ == "__main__":
    main()
