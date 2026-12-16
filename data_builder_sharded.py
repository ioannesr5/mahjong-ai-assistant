"""分片式のデータセット構築 —— いつ止めても、同じコマンドで続きから再開できる (data_v5 用)。

【なぜ要るか 2026-09-15】data_v5 は 2019-2024 の 1,098,586 対局。data_v4 (184,425 対局) の
実測構築時間は 1 時間 26 分 (train 1:17 / val 0:04 / test 0:04) なので、約 6 倍の 8.5 時間かかる。
data_builder.py は split ごとに 1 本の h5 を mode="w" で書くので、**途中で止めると
split まるごと (train なら 7 時間ぶん) を失い、再開は最初から**。しかも HDF5 は書き込み中に
電源ごと落ちるとファイル全体が壊れうる。この機械は勝手に再起動する (§53: Kernel-Power 109 が
三回)。使用者も途中で計算機を使うために止めることがある (§59)。

【作り】
  ・split を固定の対局数ごとの分片に割る (既定 20,000 対局 ≈ 1 片 9 分)
  ・分片は <name>.h5.tmp に書き、閉じてから os.replace で本名にする。**本名がある = 完成**
  ・止める合図 (目印ファイル / Ctrl+C / Ctrl+Break) は対局ごとに見る。途中の分片は捨てる。
    失うのは高々 1 分片
  ・止まったときの終了コードは **3**。0 は「全部できて検査も通った」ときだけ
    (§59: 学習器が止まって 0 を返し、連鎖が 21% の腕を完成と取り違えかけた)
  ・全分片が揃ったら split ごとに仮想データセット (VDS) で 1 本に見せ、
    **最後に** build_manifest.json を書く。これが完成の印

【2024 年の切分を保つ —— data_v5 が正しくあるための条件】
data_builder.py は全牌譜を 1 つの種で混ぜて切る。6 年ぶんで同じことをすると 2024 年の対局の
行き先が変わり、**data_v4 の val に居た対局が data_v5 の train に入る**。精度の比較は
すべて data_v4 の val で行っているので、v5 で学習したモデルは「見た対局」で採点され、
数字が黙って膨らむ。そこで --preserve-dir (2024) の牌譜は data_builder.py と **同じ手順** で
切り直し、data_v4 に記録された source_manifest_sha256 と三 split とも一致することを
確かめてから使う (2026-09-15 に全件で一致を確認済み)。一致しなければ中止。
残りの年は別に切り、split ごとに合併して種で並べ替える
(--train-limit の「先頭 N 行は対局の無作為抽出」を保つため)。

【決定性】pool.imap (順序付き) を使う。牌譜解析の乱数は call_negative_rate=1.0 のとき
結果に効かない (rng.random() < 1.0 は常に真) ので、同じ入力なら分片の中身は毎回同じ。
だから「止めて再開した構築」と「一息の構築」は逐行一致するはずで、試験はそれを確かめる。
1.0 以外は pid に依存した乱数で中身が変わるので拒む。

【VDS の罠】分片ファイルが 1 つ欠けると、VDS は **例外を出さずにその範囲を 0 で返す** (実測)。
CLAUDE.md 第五条の 5.5 GB の 0 と同じ形。dataset_ready.py と学習器の読み込み側で
分片の存在と行数を確かめる。

終了コード: 0 = 完成 / 1 = 誤り (中止) / 3 = 一時停止 (同じコマンドで再開)
一時停止のしかた: 目印ファイル (既定 build_stop.flag) を作る。または Ctrl+C / Ctrl+Break。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
from collections import Counter

import h5py
import numpy as np

import data_builder as DB

EXIT_DONE, EXIT_ERROR, EXIT_PAUSED = 0, 1, 3
SPLITS = ("train", "val", "test")
RATIO = (0.90, 0.05, 0.05)
MANIFEST = "build_manifest.json"
CONFIG = "build_config.json"
# 分片の中身に効くソース。これが変われば同じ分片は作れないので、再開を拒む
CODE_FILES = ("data_builder.py", "data_builder_sharded.py", "mjai_parser.py",
              "feature_extractor.py", "state_codec.py", "actions.py",
              # 特徴量 v2 (2026-09-16) と放銃点数 (dealin_value.py)
              "feature_extractor_v2.py", "hand_efficiency.py", "shanten_fast.py", "dealin_value.py")


def list_logs(d: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(d, "**", "*.mjson"), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True))
    return files


def legacy_split(files_sorted: list[str], seed: int) -> dict[str, list[str]]:
    """data_builder.build_dataset と同じ手順の分割。data_v3 / data_v4 はこれで切られた。"""
    rng = np.random.default_rng(seed)
    files = [files_sorted[i] for i in rng.permutation(len(files_sorted))]
    n_train = int(len(files) * RATIO[0])
    n_val = int(len(files) * RATIO[1])
    return {"train": files[:n_train], "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:]}


def ordered_digest(paths: list[str]) -> str:
    """並び順まで含めた摘要。DB.manifest_digest は並べ替えてから取るので順序を見ない。"""
    h = hashlib.sha256()
    for p in paths:
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def code_digest() -> str:
    """分片の中身に効くソースの摘要。改行コードは揃えてから取る
    (git が LF/CRLF を書き換えただけで再開を拒まないように)。"""
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in CODE_FILES:
        with open(os.path.join(here, name), "rb") as fh:
            h.update(name.encode("utf-8"))
            h.update(fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def shard_name(split: str, k: int) -> str:
    return f"{split}_shard_{k:04d}.h5"


def safe_replace(src: str, dst: str, retries: int = 5, delay: float = 1.5) -> None:
    """Windows でウイルス対策等の読みハンドルと衝突した際のリトライ付き原子的置換。"""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay * (attempt + 1))


def atomic_write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    safe_replace(tmp, path)


def load_expected_digests(src: str) -> dict[str, str]:
    """保つべき切分の摘要。既存データセットのディレクトリ (h5 の属性) か {split: 摘要} の json。"""
    if os.path.isdir(src):
        out = {}
        for sp in SPLITS:
            with h5py.File(os.path.join(src, f"{sp}_dataset.h5"), "r") as f:
                out[sp] = str(f.attrs["source_manifest_sha256"])
        return out
    with open(src, encoding="utf-8") as fh:
        return {sp: str(v) for sp, v in json.load(fh).items()}


def _key(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def plan_splits(cli) -> tuple[dict[str, list[str]], dict]:
    all_files = list_logs(cli.logs)
    if not all_files:
        raise SystemExit(f"★ 牌譜が見つからない: {cli.logs}")
    info: dict = {"total_games": len(all_files)}
    if cli.no_preserve_split:
        info["preserve"] = None
        return legacy_split(all_files, cli.seed), info

    pres = list_logs(cli.preserve_dir)
    pres_keys = {_key(p) for p in pres}
    all_keys = {_key(p) for p in all_files}
    if not pres or not pres_keys <= all_keys:
        raise SystemExit(f"★ --preserve-dir {cli.preserve_dir} の牌譜が --logs {cli.logs} の下に揃っていない")
    kept = legacy_split(pres, cli.preserve_seed)
    want = load_expected_digests(cli.preserve_from)
    for sp in SPLITS:
        got = DB.manifest_digest(kept[sp])
        if got != want.get(sp):
            raise SystemExit(f"★ {sp}: 保つべき切分を再現できない。摘要 {got[:16]} / "
                             f"期待 {str(want.get(sp))[:16]}。中止")

    others = [p for p in all_files if _key(p) not in pres_keys]
    order_from = getattr(cli, "order_from", None)
    if order_from:
        return _plan_from_existing_order(kept, others, order_from, info, cli)
    new = legacy_split(others, cli.seed)
    rng = np.random.default_rng([cli.seed, 1])
    plan = {}
    for sp in SPLITS:
        union = kept[sp] + new[sp]
        plan[sp] = [union[i] for i in rng.permutation(len(union))]

    # 検査: どの牌譜も 1 つの split にだけ居て、全件が計画に載っている
    seen: dict[str, str] = {}
    for sp in SPLITS:
        for p in plan[sp]:
            k = _key(p)
            if k in seen:
                raise SystemExit(f"★ {os.path.basename(p)} が {seen[k]} と {sp} の両方に居る")
            seen[k] = sp
    if len(seen) != len(all_files):
        raise SystemExit(f"★ 計画に載った牌譜 {len(seen)} が全体 {len(all_files)} と合わない")
    info["preserve"] = {
        "dir": _key(cli.preserve_dir), "seed": cli.preserve_seed,
        "digests": {sp: want[sp] for sp in SPLITS},
        "kept_games": {sp: len(kept[sp]) for sp in SPLITS},
        "new_games": {sp: len(new[sp]) for sp in SPLITS},
    }
    return plan, info


def existing_game_order(h5_path: str) -> np.ndarray:
    """既存データセットの行に現れる game_id を、現れた順に (対局ごとに 1 回) 返す。

    DatasetWriter は対局単位でまとめて追記するので、同じ game_id の行は連続している。
    連続していなければ前提が崩れているので止める。
    """
    order = []
    last = None
    with h5py.File(h5_path, "r") as f:
        ds = f["game_id"]
        n = ds.shape[0]
        step = 1 << 22
        for o in range(0, n, step):
            g = ds[o:o + step].astype(np.int64)
            head = np.ones(len(g), dtype=bool)
            head[1:] = g[1:] != g[:-1]
            if last is not None and g[0] == last:
                head[0] = False
            order.append(g[head])
            last = int(g[-1])
    order = np.concatenate(order)
    if len(np.unique(order)) != len(order):
        raise SystemExit(f"★ {h5_path} の game_id が連続していない (同じ対局が離れて現れる)")
    return order


def _plan_from_existing_order(kept, others, src, info, cli):
    """【--order-from 2026-09-17】既存データセット (data_v4) と **行の並びも game_id も同じ** 計画を作る。

    特徴量 v2 の試走で、v1 の腕 (data_v4 で学習済み) と同じ種の学習器が **同じ局面を同じ順に** 読むようにするため。
    game_id は data_builder.py と同じく「legacy_split の並びでの番号」。data_v4 に現れない対局
    (v1 で解析に失敗したもの) は末尾に回す。
    """
    if others:
        raise SystemExit(f"★ --order-from は --logs が --preserve-dir と同じ牌譜のときだけ使える "
                         f"(ほかに {len(others)} 局ある)")
    plan, ids = {}, {}
    for sp in SPLITS:
        order = existing_game_order(os.path.join(src, f"{sp}_dataset.h5"))
        n = len(kept[sp])
        if len(order) and (order.min() < 0 or order.max() >= n):
            raise SystemExit(f"★ {src} の {sp} の game_id が範囲 0..{n - 1} を外れる")
        missing = np.setdiff1d(np.arange(n), order)
        full = np.concatenate([order, missing]).astype(np.int64)
        plan[sp] = [kept[sp][int(g)] for g in full]
        ids[sp] = full.tolist()
        print(f"  [順序] {sp}: {src} の並び {len(order):,} 局 + 現れない {len(missing)} 局を末尾へ", flush=True)
    info["preserve"] = {"dir": _key(cli.preserve_dir), "seed": cli.preserve_seed,
                        "kept_games": {sp: len(kept[sp]) for sp in SPLITS}}
    info["order_from"] = _key(src)
    info["game_ids"] = ids
    return plan, info


class Stopper:
    """止める合図をまとめる。目印ファイル / SIGINT (Ctrl+C) / SIGBREAK (Ctrl+Break)。"""

    def __init__(self, flag: str | None, debug_after: int = 0):
        self.flag = flag
        self.why = ""
        self.debug_after = debug_after
        self.games = 0
        for name in ("SIGINT", "SIGBREAK"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), self._on_signal)
                except (ValueError, OSError):
                    pass

    def _on_signal(self, signum, _frame):
        try:
            signal.signal(signum, signal.SIG_DFL)   # 2 回目は即座に落ちる
        except (ValueError, OSError):
            pass
        self.why = signal.Signals(signum).name
        print(f"\n -> [Pause] {self.why} を受け取った。今の分片を捨てて止まる"
              " (もう一度で即終了)", flush=True)

    def tick(self) -> None:
        self.games += 1
        if self.debug_after and self.games == self.debug_after and self.flag:
            open(self.flag, "w").close()     # 試験専用: 決まった対局数で目印を置く

    def __call__(self) -> str:
        if self.why:
            return self.why
        if self.flag and os.path.exists(self.flag):
            return f"目印ファイル {self.flag}"
        return ""


def _worker_init_quiet(call_negative_rate: float, seed: int, skill_path: str | None,
                       features: str = "v1") -> None:
    """子は Ctrl+C を無視する。止めるのは親の役目 (子が先に死ぬと分片の途中で壊れる)。"""
    for name in ("SIGINT", "SIGBREAK"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), signal.SIG_IGN)
            except (ValueError, OSError):
                pass
    DB._worker_init(call_negative_rate, seed, skill_path, features)


def state_column(features: str) -> str:
    return "state_v2_bin" if features == "v2" else "state_bin"


def shard_status(path: str, split: str, k: int, files: list[str], first_game: int,
                 features: str = "v1") -> str:
    """本名の分片が今回の計画どおりの完成品か。'ok' または 'bad:<理由>'。"""
    try:
        with h5py.File(path, "r") as f:
            a = f.attrs
            n = f["target_action"].shape[0]
            checks = [
                (int(a.get("shard_complete", 0)) == 1, "完成印なし"),
                (str(a.get("split")) == split, "split 違い"),
                (int(a.get("shard_index", -1)) == k, "分片番号違い"),
                (int(a.get("shard_first_game", -1)) == first_game, "先頭対局番号違い"),
                (int(a.get("shard_num_games", -1)) == len(files), "対局数違い"),
                (str(a.get("shard_order_sha256")) == ordered_digest(files), "対局の並び違い"),
                ("report" in a and json.loads(a["report"])["num_samples"] == n, "行数と報告が違う"),
                (str(a.get("feature_version")) == DB.version_meta(features)["feature_version"], "特徴量の版違い"),
                (all(name in f and f[name].shape[0] == n for name in DB.fields_for(features)),
                 "列ごとの行数が揃わない"),
            ]
    except Exception as exc:
        return f"bad:開けない ({type(exc).__name__})"
    for ok, why in checks:
        if not ok:
            return f"bad:{why}"
    return "ok"


def build_shard(pool, split, k, files, first_game, out_dir, compression, verify_every,
                meta, stopper, features: str = "v1", game_ids=None):
    """1 分片を作る。止める合図が来たら途中の分片を捨てて None を返す。"""
    final = os.path.join(out_dir, shard_name(split, k))
    tmp = final + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)                   # 前回途中で止まった分片。未完成の中間物
    writer = DB.DatasetWriter(tmp, compression=compression, fields=DB.fields_for(features))
    failures: Counter = Counter()
    next_verify = 0
    # game_ids があれば (--order-from) その番号を書く。無ければ計画内の位置 (従来どおり)
    items = [(game_ids[first_game + i] if game_ids is not None else first_game + i, p)
             for i, p in enumerate(files)]
    last = len(items) - 1
    for i, (arrays, err) in enumerate(pool.imap(DB._worker_parse, items, chunksize=4)):
        if err:
            failures[err] += 1
        else:
            writer.append(arrays)
            if writer.n >= next_verify:
                if features == "v2":
                    from feature_extractor_v2 import unpack_to_model_input_v2
                    restored = unpack_to_model_input_v2(arrays["state_v2_bin"][0], arrays["state_v2_cnt"][0])
                    assert restored.shape == (130, 4, 9), restored.shape
                else:
                    restored = DB.unpack_state(arrays["state_bin"][0], arrays["state_ctx"][0],
                                               arrays["state_dec"][0])
                    assert restored.shape == (256, 4, 9), restored.shape
                assert not np.isnan(arrays["cond_vec"]).any(), "cond_vec に NaN が含まれる"
                rows_idx = np.arange(len(arrays["target_action"]))
                assert (arrays["legal_mask"][rows_idx, arrays["target_action"]] == 1).all(), "正解手が非合法"
                next_verify = writer.n + verify_every
        stopper.tick()
        # 最後の対局まで書けたなら、合図があっても分片は完成させる (境界で止まる)
        if i != last and stopper():
            writer.h5.close()
            os.remove(tmp)
            return None
    n_fail = sum(failures.values())
    if n_fail > max(5, int(0.01 * len(items))):
        writer.h5.close()
        os.remove(tmp)
        raise RuntimeError(f"分片 {split} {k:04d} の解析失敗が多すぎる ({n_fail}/{len(items)}): {dict(failures)}")
    report = writer.close({
        **meta, "split": split, "shard_index": k, "shard_first_game": first_game,
        "shard_num_games": len(files), "source_manifest_sha256": DB.manifest_digest(files),
        "shard_order_sha256": ordered_digest(files),
        "shard_failures": json.dumps(dict(failures)), "shard_complete": 1,
    })
    safe_replace(tmp, final)
    return {"rows": report["num_samples"], "failures": dict(failures)}


def assemble_split(out_dir: str, split: str, shard_list, meta: dict, features: str = "v1") -> dict:
    """全分片を VDS で 1 本に見せる。作った後、各分片の先頭行と末尾行を VDS から読み戻して照合する。"""
    rows, reports = [], []
    for k, _files, _first in shard_list:
        with h5py.File(os.path.join(out_dir, shard_name(split, k)), "r") as f:
            rows.append(f["target_action"].shape[0])
            reports.append(json.loads(f.attrs["report"]))
    total = sum(rows)
    final = os.path.join(out_dir, f"{split}_dataset.h5")
    tmp = final + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)

    dist: Counter = Counter()
    for r in reports:
        dist.update(r["action_distribution"])
    n_all = sum(r["num_samples"] for r in reports)
    smean = sum(r["score_mean"] * r["num_samples"] for r in reports) / max(1, n_all)
    ssq = sum((r["score_rms"] ** 2) * r["num_samples"] for r in reports) / max(1, n_all)
    report = {"num_samples": n_all, "action_distribution": dict(dist),
              "score_mean": smean, "score_rms": ssq ** 0.5}
    all_files = [p for _k, fl, _f in shard_list for p in fl]

    with h5py.File(tmp, "w") as f:
        for name, (shape, dtype) in DB.fields_for(features).items():
            lay = h5py.VirtualLayout(shape=(total, *shape), dtype=dtype)
            o = 0
            for (k, _fl, _f), n in zip(shard_list, rows):
                if n:
                    # 相対パス: VDS と同じディレクトリの分片を指す (ディレクトリごと動かせる)
                    lay[o:o + n] = h5py.VirtualSource(shard_name(split, k), name, shape=(n, *shape))
                    o += n
            f.create_virtual_dataset(name, lay)
        for key, value in {**meta, "split": split,
                           "source_manifest_sha256": DB.manifest_digest(all_files),
                           "sharded": 1, "num_shards": len(shard_list),
                           "report": json.dumps(report, ensure_ascii=False)}.items():
            f.attrs[key] = value
    safe_replace(tmp, final)

    with h5py.File(final, "r") as f:
        if f["target_action"].shape[0] != total:
            raise SystemExit(f"★ {split} の VDS の行数 {f['target_action'].shape[0]} が {total} と違う")
        o = 0
        for (k, _fl, _f), n in zip(shard_list, rows):
            if n:
                with h5py.File(os.path.join(out_dir, shard_name(split, k)), "r") as g:
                    for name in ("target_action", state_column(features), "game_id"):
                        for i in (0, n - 1):
                            if not np.array_equal(f[name][o + i], g[name][i]):
                                raise SystemExit(f"★ {split} 分片 {k} の {name}[{i}] が VDS と合わない")
                o += n
    return {"rows": total,
            "shards": [{"index": k, "file": shard_name(split, k), "rows": n, "games": len(fl)}
                       for (k, fl, _f), n in zip(shard_list, rows)]}


def _paused(cli, why: str, done: int, total: int) -> int:
    print(f"\n*** [一時停止] {why} により停止。分片 {done}/{total} 済み ***", flush=True)
    print("    同じコマンドをもう一度実行すれば続きから再開する。", flush=True)
    if cli.stop_file and os.path.exists(cli.stop_file):
        try:
            os.remove(cli.stop_file)      # 消さないと次の起動が即座にまた止まる
            print(f"    ({cli.stop_file} は消した)", flush=True)
        except OSError:
            print(f"    ★ {cli.stop_file} を消せなかった。手で消すこと", flush=True)
    return EXIT_PAUSED


def run(cli) -> int:
    DB._use_utf8_stdout()
    if cli.call_negative_rate != 1.0:
        print("★ call_negative_rate != 1.0 では牌譜解析が pid に依存した乱数を使い、"
              "再開すると分片の中身が変わる。分片式では拒む")
        return EXIT_ERROR
    compression = None if cli.compression == "none" else cli.compression
    os.makedirs(cli.out, exist_ok=True)

    try:
        plan, info = plan_splits(cli)
        game_ids = info.pop("game_ids", None)
    except SystemExit as exc:
        print(exc)
        return EXIT_ERROR

    S = cli.shard_games
    cfg = json.loads(json.dumps({
        "logs": _key(cli.logs), "preserve": info.get("preserve"),
        "no_preserve_split": cli.no_preserve_split, "seed": cli.seed, "shard_games": S,
        "compression": cli.compression, "call_negative_rate": cli.call_negative_rate,
        "skill_index": cli.skill_index, "order_from": info.get("order_from"),
        "schema_version": DB.version_meta(cli.features)["schema_version"],
        "feature_version": DB.version_meta(cli.features)["feature_version"], "code_sha256": code_digest(),
        "plan_order_sha256": {sp: ordered_digest(plan[sp]) for sp in SPLITS},
        "games": {sp: len(plan[sp]) for sp in SPLITS},
    }))
    cfg_path = os.path.join(cli.out, CONFIG)
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            old = json.load(fh)
        if old != cfg:
            diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
            print(f"★ {cfg_path} の構成と今回の構成が違う: {diff}")
            print("   別の構成で作った分片を混ぜてしまうので拒む")
            return EXIT_ERROR
    else:
        atomic_write_json(cfg_path, cfg)

    man_path = os.path.join(cli.out, MANIFEST)
    if os.path.exists(man_path):
        print(f"[完成済み] {man_path} がある。何もしない")
        return EXIT_DONE

    shards = {sp: [(k, plan[sp][k * S:(k + 1) * S], k * S)
                   for k in range(math.ceil(len(plan[sp]) / S))] for sp in SPLITS}
    total = sum(len(v) for v in shards.values())
    done, bad = 0, []
    for sp in SPLITS:
        for k, fl, first in shards[sp]:
            p = os.path.join(cli.out, shard_name(sp, k))
            if os.path.exists(p):
                st = shard_status(p, sp, k, fl, first, cli.features)
                if st == "ok":
                    done += 1
                else:
                    bad.append((p, st))
    if bad:
        for p, st in bad[:10]:
            print(f"★ 本名の分片が検査に落ちた: {p} ({st})")
        print("   本名の分片は閉じてから改名したものだけのはず。自動では消さない。原因を調べること")
        return EXIT_ERROR

    pres = info.get("preserve")
    print(f"[計画] 牌譜 {info['total_games']:,} 局 / " +
          " / ".join(f"{sp} {len(plan[sp]):,}" for sp in SPLITS))
    if pres:
        print(f"  2024 の切分を保持 (data_v4 の摘要と一致): " +
              " / ".join(f"{sp} {pres['kept_games'][sp]:,}" for sp in SPLITS))
    print(f"[分片] 1 片 {S:,} 対局 / 全 {total} 片のうち {done} 片済み", flush=True)

    stopper = Stopper(cli.stop_file, cli.debug_stop_after_games)
    if stopper():
        print(f"★ 起動時点で {cli.stop_file} がある。消してから実行すること")
        return EXIT_ERROR

    meta = {**DB.version_meta(cli.features),
            "action_space": "pymahjong-54", "builder_git_hash": DB.git_hash(),
            "builder": "data_builder_sharded", "build_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seed": cli.seed, "call_negative_rate": cli.call_negative_rate}

    if done < total:
        if cli.features == "v2":
            import shanten_fast
            shanten_fast._tables()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=cli.workers, initializer=_worker_init_quiet,
                      initargs=(cli.call_negative_rate, cli.seed, cli.skill_index, cli.features)) as pool:
            for sp in SPLITS:
                for k, fl, first in shards[sp]:
                    if os.path.exists(os.path.join(cli.out, shard_name(sp, k))):
                        continue
                    why = stopper()
                    if why:
                        return _paused(cli, why, done, total)
                    t0 = time.time()
                    res = build_shard(pool, sp, k, fl, first, cli.out, compression,
                                      cli.verify_every, meta, stopper, cli.features,
                                      game_ids[sp] if game_ids else None)
                    if res is None:
                        return _paused(cli, stopper(), done, total)
                    done += 1
                    fail = f" / 解析失敗 {res['failures']}" if res["failures"] else ""
                    print(f"[分片] {sp} {k:04d} 完了: {len(fl):,} 対局 / {res['rows']:,} 行 / "
                          f"{(time.time() - t0) / 60:.1f} 分  ({done}/{total}){fail}", flush=True)

    why = stopper()
    if why:
        return _paused(cli, why, done, total)
    summary = {}
    for sp in SPLITS:
        if shards[sp]:
            summary[sp] = assemble_split(cli.out, sp, shards[sp], meta, cli.features)
            print(f"[組立] {sp}_dataset.h5: {summary[sp]['rows']:,} 行 / {len(shards[sp])} 片", flush=True)

    atomic_write_json(man_path, {
        "complete": True, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": cfg, "info": info,
        "splits": {sp: {"rows": s["rows"], "games": len(plan[sp]), "shards": s["shards"]}
                   for sp, s in summary.items()},
    })
    print(f"[完成] {man_path} を書いた (完成の印)", flush=True)
    return EXIT_DONE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="data/logs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preserve-dir", default="data/logs/2024_mjai",
                    help="切分を既存データセットと同じに保つ牌譜のディレクトリ")
    ap.add_argument("--preserve-seed", type=int, default=20260818)
    ap.add_argument("--preserve-from", default="data_v4",
                    help="保つべき切分の摘要の出どころ。既存データセットのディレクトリか {split: 摘要} の json")
    ap.add_argument("--no-preserve-split", action="store_true",
                    help="切分を保たない (data_v4 の val が train に入りうる。比較には使えない)")
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--shard-games", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--call-negative-rate", type=float, default=1.0)
    ap.add_argument("--compression", default="lzf", choices=["lzf", "gzip", "none"])
    ap.add_argument("--skill-index", default=None)
    ap.add_argument("--verify-every", type=int, default=20000)
    ap.add_argument("--stop-file", default="build_stop.flag",
                    help="このファイルを作ると今の分片を捨てて止まる (終了コード 3)")
    ap.add_argument("--debug-stop-after-games", type=int, default=0, help="試験専用")
    ap.add_argument("--order-from", default=None,
                    help="既存データセットと行の並び・game_id を同じにする (特徴量の版の比較用)。"
                         "--logs が --preserve-dir と同じ牌譜のときだけ")
    ap.add_argument("--features", default="v1", choices=["v1", "v2"],
                    help="特徴量の版。v2 は 特征v2规格.md (schema 6、ラベル修正込み)")
    cli = ap.parse_args()
    return run(cli)


if __name__ == "__main__":
    sys.exit(main())
