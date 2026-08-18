"""
学習パイプラインの自動実行 (End-to-end pipeline runner)

    データ構築 -> 順位予測器 -> 教師あり学習 -> 一致率ベンチマーク -> 行動プローブ -> PPO

【単に順番に流すだけではない】

1. 各ステージの間に **ゲート (受け入れ判定)** がある。
   このプロジェクトが壊れていた原因は、どれも「気付かないまま次に進めた」ことだった:

     * 字牌が全て 1m として解析されていた       -> データゲートが打牌分布で検出
     * 立直/和了/パスのサンプルが 1 件も無かった -> データゲートがアクション分布で検出
     * target_score が全部ゼロだった             -> データゲートが分散で検出
     * 出力行が未学習のまま死んでいた             -> SL ゲートが重みノルムで検出
     * 鳴ける場面で必ず鳴いていた                 -> 一致率ゲートが人間との乖離で検出
     * 和了できる場面でパスしていた               -> プローブゲートが和了実行率で検出

   引っかかったらそこで止まり、何をどう直すかを表示する。

2. **どこまで終わっているかを自動検出** して、その続きから再開する。
   「ファイルがあるか」ではなく「そのステージが最後まで終わったか」を見るので、
   データ構築を Ctrl+C で止めた場合や、途中でクラッシュした場合も正しく再開できる。
   上流をやり直したときは、下流が古くなったことも検出して作り直す。

usage:
    python run_pipeline.py                # 続きから自動で実行 (PPO は起動しない)
    python run_pipeline.py --status       # 状態を表示するだけ
    python run_pipeline.py --with-ppo     # PPO まで通しで
    python run_pipeline.py --only sl      # 1 ステージだけ
    python run_pipeline.py --force        # 完了済みでもやり直す
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

# --- 成果物のパス ---------------------------------------------------------
DATA_DIR = "data_v3"
GRP_PATH = "placement_model.pth"
SL_MODEL = "smart_mahjong_base_policy_v3.pth"
SL_FROZEN = "sl_baseline_frozen.pth"
SL_METRICS = "sl_metrics_v3.json"
AGREEMENT_JSON = "agreement_report.json"
PROBE_JSON = "probe_report.json"
SL_RESUME = "sl_train_state.pth"

EXPECTED_SCHEMA = 4
SPLITS = ("train", "val", "test")

# --- 受け入れ基準 ---------------------------------------------------------
MIN_HONOR_DISCARD_RATIO = 0.15  # 字牌打牌の比率 (1m 潰れバグの番人)
MAX_SINGLE_TILE_RATIO = 0.12  # 単一の牌が打牌の何割を超えたら異常か
REQUIRED_ACTIONS = ("RIICHI", "RON", "TSUMO", "PASS_RESPONSE", "PASS_RIICHI")
MIN_GRP_RANK_ACC = 0.35  # 無作為は 0.25
MIN_SL_DISCARD_TOP1 = 0.55
MIN_DEAD_ROW_RATIO = 0.5  # 打牌行ノルム中央値に対する比
MIN_AGARI_RATE = 0.95
CALL_RATE_RANGE = (0.10, 0.55)
MAX_STYLE_DIVERGENCE = 2.0  # 人間とモデルの鳴き率/立直率の許容倍率


class GateFailure(Exception):
    """受け入れ基準を満たさなかった"""


def log(message: str) -> None:
    print(message, flush=True)


def banner(title: str) -> None:
    log("")
    log("=" * 70)
    log(f"  {title}")
    log("=" * 70)


def run(command: list[str]) -> None:
    log("$ " + " ".join(command))
    result = subprocess.run(command, cwd=SCRIPT_DIR)
    if result.returncode != 0:
        raise GateFailure(f"コマンドが失敗しました (exit {result.returncode})")


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def split_paths(args) -> list[str]:
    return [os.path.join(args.data, f"{name}_dataset.h5") for name in SPLITS]


# ==========================================================================
# ステージ本体
# ==========================================================================
def stage_data(args) -> None:
    command = [
        PYTHON, "data_builder.py",
        "--out", args.data,
        "--workers", str(args.data_workers),
        "--logs", args.logs,
    ]
    if args.max_files:
        command += ["--max-files", str(args.max_files)]
    run(command)


def stage_grp(args) -> None:
    run([
        PYTHON, "placement_model.py",
        "--logs", args.logs,
        "--max-files", str(args.grp_files),
        "--out", GRP_PATH,
    ])


def stage_sl(args) -> None:
    command = [
        PYTHON, "supervised_trainer.py",
        "--data", args.data,
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.sl_workers),
        "--accumulation-steps", str(args.accumulation_steps),
        "--val-interval", str(args.val_interval),
        "--val-samples", str(args.val_samples),
        "--patience", str(args.patience),
    ]
    # エポック数は既定ではサンプル予算から自動計算させる
    if args.epochs is not None:
        command += ["--epochs", str(args.epochs)]
    else:
        command += ["--max-samples", str(args.max_samples)]
    run(command)


def stage_agreement(args) -> None:
    run([
        PYTHON, "benchmark_agreement.py",
        "--data", args.data,
        "--model", SL_FROZEN,
        "--split", "test",
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.sl_workers),
        "--out", AGREEMENT_JSON,
    ])


def stage_probe(args) -> None:
    run([
        PYTHON, "probe_policy_behavior.py", SL_FROZEN, str(args.probe_steps),
        "--json", PROBE_JSON,
    ])


def stage_ppo(args) -> None:
    log("PPO は終了条件が無い長時間実行です。Ctrl+C で停止できます。")
    run([PYTHON, "rl_ppo_trainer.py"])


# ==========================================================================
# 完了検出 (断点続行のための状態判定)
# ==========================================================================
# 「ファイルがあるか」ではなく「そのステージが最後まで終わったか」を判定する。
# 例: data_builder は train -> val -> test の順に書くので、途中で止めると
#     train_dataset.h5 は存在するが中身は不完全。
#     HDF5 の attrs["report"] は close() のときにだけ書かれるので、
#     これがあるかどうかが「そのスプリットを書き終えたか」の確実な signal になる。
def check_data(args) -> tuple[bool, str]:
    import h5py

    for name, path in zip(SPLITS, split_paths(args)):
        if not os.path.exists(path):
            return False, f"{name} スプリットが未作成"
        try:
            with h5py.File(path, "r") as f:
                attrs = dict(f.attrs)
                if "report" not in attrs:
                    return False, f"{name} が書き込み途中 (report 属性なし)"
                if int(attrs.get("schema_version", -1)) != EXPECTED_SCHEMA:
                    return False, (
                        f"{name} の schema_version={attrs.get('schema_version')} "
                        f"は現行 {EXPECTED_SCHEMA} と異なる — 作り直しが必要"
                    )
                if f["target_action"].shape[0] == 0:
                    return False, f"{name} が空"
        except OSError as exc:
            return False, f"{name} を開けません ({type(exc).__name__}) — 作成中の可能性"
    return True, ""


def check_grp(args) -> tuple[bool, str]:
    if not os.path.exists(GRP_PATH):
        return False, "未作成"
    try:
        import torch

        payload = torch.load(GRP_PATH, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"読み込めません ({type(exc).__name__})"
    if "val_rank_acc" not in payload:
        return False, "学習途中の可能性 (指標が入っていない)"
    return True, ""


def check_sl(args) -> tuple[bool, str]:
    for path in (SL_MODEL, SL_FROZEN, SL_METRICS):
        if not os.path.exists(path):
            return False, f"{path} が未作成"
    try:
        read_json(SL_METRICS)
    except (OSError, ValueError) as exc:
        return False, f"{SL_METRICS} を読めません ({type(exc).__name__})"
    return True, ""


def _check_json(path: str, required_key: str) -> tuple[bool, str]:
    if not os.path.exists(path):
        return False, "未作成"
    try:
        if required_key not in read_json(path):
            return False, "内容が不完全"
    except (OSError, ValueError):
        return False, "読めません"
    return True, ""


def check_agreement(args) -> tuple[bool, str]:
    return _check_json(AGREEMENT_JSON, "by_decision_type")


def check_probe(args) -> tuple[bool, str]:
    return _check_json(PROBE_JSON, "agari_rate")


def check_ppo(args) -> tuple[bool, str]:
    return False, "常に実行対象 (終了条件なし)"


# ==========================================================================
# ゲート (受け入れ判定)
# ==========================================================================
def gate_data(args) -> None:
    import h5py

    path = os.path.join(args.data, "train_dataset.h5")
    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
        n = f["target_action"].shape[0]
        sample = min(n, 400_000)
        actions = f["target_action"][:sample]
        scores = f["target_score"][:sample]
        finals = f["target_score_final"][:sample]

    report = json.loads(attrs.get("report", "{}"))
    distribution = report.get("action_distribution", {})

    missing = [name for name in REQUIRED_ACTIONS if distribution.get(name, 0) == 0]
    if missing:
        raise GateFailure(
            f"以下のアクションのサンプルが 1 件もありません: {missing}"
            "\n  -> 対応する出力行が未学習のまま死に、"
            "『和了できる場面でパスする』方策になります。"
            "\n     mjai_parser.py のサンプル生成を確認してください。"
        )

    discards = actions[(actions >= 0) & (actions < 34)]
    if len(discards) == 0:
        raise GateFailure("打牌サンプルがありません")
    counts = [int((discards == t).sum()) for t in range(34)]
    total = sum(counts)
    honor_ratio = sum(counts[27:]) / total
    top_ratio = max(counts) / total

    if honor_ratio < MIN_HONOR_DISCARD_RATIO:
        raise GateFailure(
            f"字牌の打牌比率が {honor_ratio:.1%} しかありません "
            f"(期待 >{MIN_HONOR_DISCARD_RATIO:.0%})"
            "\n  -> 字牌が別の牌として解析されている疑いがあります。"
            "\n     feature_extractor.parse_tile と牌譜の牌表記を確認してください。"
        )
    if top_ratio > MAX_SINGLE_TILE_RATIO:
        worst = counts.index(max(counts))
        raise GateFailure(
            f"牌 ID {worst} が打牌の {top_ratio:.1%} を占めています "
            f"(期待 <{MAX_SINGLE_TILE_RATIO:.0%})"
            "\n  -> 複数の牌が 1 つの ID に潰れている疑いがあります。"
        )
    if float(scores.std()) < 1e-6:
        raise GateFailure(
            "target_score の分散がゼロです。局収支ラベルが埋まっていません。"
            "\n  -> 価値ヘッドが定数を学習します。mjai_parser の deltas 読み取りを確認。"
        )
    if float(finals.std()) < 1e-6:
        raise GateFailure("target_score_final の分散がゼロです。終局順位点が未実装です。")

    log(f"  OK サンプル数: {report.get('num_samples', n):,}")
    log(f"  OK 字牌の打牌比率: {honor_ratio:.1%}   最頻牌の比率: {top_ratio:.1%}")
    log("  OK 宣言系: " + ", ".join(f"{k}={distribution.get(k, 0):,}" for k in REQUIRED_ACTIONS))
    log(f"  OK 局収支 std={float(scores.std()):.3f}  終局順位点 std={float(finals.std()):.3f}")


def gate_grp(args) -> None:
    import torch

    from placement_model import GRPEvaluator

    payload = torch.load(GRP_PATH, map_location="cpu", weights_only=False)
    accuracy = float(payload.get("val_rank_acc", 0.0))
    if accuracy < MIN_GRP_RANK_ACC:
        raise GateFailure(
            f"順位予測の的中率が {accuracy:.3f} しかありません "
            f"(無作為 0.25、期待 >{MIN_GRP_RANK_ACC})"
        )

    evaluator = GRPEvaluator(GRP_PATH)
    lead = evaluator.expected_placement([50000, 16000, 17000, 17000], 0, 1, 4, 0, 0, 0)
    trail = evaluator.expected_placement([16000, 50000, 17000, 17000], 0, 1, 4, 0, 0, 0)
    if lead <= trail + 0.5:
        raise GateFailure(
            f"オーラスのトップ目 ({lead:+.3f}) とラス目 ({trail:+.3f}) が分離していません"
        )
    log(f"  OK 順位的中率 {accuracy:.3f}")
    log(f"  OK オーラス トップ目 {lead:+.3f} vs ラス目 {trail:+.3f}")


def gate_sl(args) -> None:
    import torch

    import actions as A

    metrics = read_json(SL_METRICS)
    top1 = float(metrics.get("acc_discard", 0.0))
    if top1 < MIN_SL_DISCARD_TOP1:
        raise GateFailure(
            f"打牌の top-1 一致率が {top1:.3f} しかありません (期待 >{MIN_SL_DISCARD_TOP1})"
            "\n  -> 特徴かラベルにまだ問題がある可能性が高いです。"
            "\n     epoch を増やして改善しないなら、データゲートの各項目を再確認してください。"
        )

    payload = torch.load(SL_MODEL, map_location="cpu", weights_only=False)
    weight = payload.get("model", payload)["policy_out.weight"].float()
    norms = weight.norm(dim=1)
    reference = float(norms[:34].median())
    dead = [
        A.ACTION_NAMES[i]
        for i in (A.RIICHI, A.RON, A.TSUMO, A.PASS_RESPONSE, A.PASS_RIICHI)
        if float(norms[i]) < reference * MIN_DEAD_ROW_RATIO
    ]
    if dead:
        raise GateFailure(
            f"以下の出力行が未学習のままです: {dead}"
            "\n  -> データセットに該当アクションのサンプルが足りていません。"
        )
    log(f"  OK 打牌 top-1={top1:.3f}  応答={metrics.get('acc_response', 0):.3f}  "
        f"立直={metrics.get('acc_riichi', 0):.3f}")
    log(f"  OK 宣言系の出力行はすべて学習済み (打牌行ノルム中央値 {reference:.3f})")


def gate_agreement(args) -> None:
    report = read_json(AGREEMENT_JSON)
    discard = report.get("by_decision_type", {}).get("打牌", {})
    top1 = float(discard.get("top1", 0.0))
    if top1 < MIN_SL_DISCARD_TOP1:
        raise GateFailure(
            f"鳳凰卓との打牌一致率が {top1:.3f} です (期待 >{MIN_SL_DISCARD_TOP1})"
        )

    problems = []
    for label in ("鳴き", "立直"):
        style = report.get("style", {}).get(label, {})
        if style.get("opportunities", 0) < 100:
            continue
        human = float(style.get("human_rate", 0.0))
        model = float(style.get("model_rate", 0.0))
        ratio = max(model / max(human, 1e-6), human / max(model, 1e-6))
        if ratio > MAX_STYLE_DIVERGENCE:
            problems.append(f"{label}率 人間 {human:.3f} vs モデル {model:.3f} ({ratio:.1f} 倍)")
    if problems:
        raise GateFailure(
            "人間との行動スタイルが乖離しています:\n    " + "\n    ".join(problems)
            + f"\n  -> 許容は {MAX_STYLE_DIVERGENCE} 倍まで。"
            "\n     鳴き率がずれている場合、PASS 負例が効いていない可能性があります。"
        )
    log(f"  OK 打牌一致率 {top1:.3f} / 行動スタイルの乖離は許容範囲内")


def gate_probe(args) -> None:
    report = read_json(PROBE_JSON)
    agari = report.get("agari_rate")
    if agari is None:
        raise GateFailure(
            "和了機会が一度も発生しませんでした。"
            "\n  -> 門前率が 0 (= 鳴きすぎ) の可能性が高いです。"
        )
    if agari < MIN_AGARI_RATE:
        raise GateFailure(
            f"和了実行率が {agari:.1%} しかありません (期待 >{MIN_AGARI_RATE:.0%})"
            "\n  -> 和了できる場面でパスしています。RON/TSUMO の出力行を確認してください。"
        )
    call_rate = report.get("call_rate")
    if call_rate is not None and not (CALL_RATE_RANGE[0] <= call_rate <= CALL_RATE_RANGE[1]):
        raise GateFailure(
            f"鳴き命中率が {call_rate:.1%} です "
            f"(期待 {CALL_RATE_RANGE[0]:.0%}〜{CALL_RATE_RANGE[1]:.0%})"
        )
    if call_rate is None:
        log(f"  OK 和了実行率 {agari:.1%} (鳴き機会なし)")
    else:
        log(f"  OK 和了実行率 {agari:.1%} / 鳴き命中率 {call_rate:.1%}")


# ==========================================================================
# ステージ表
# ==========================================================================
STAGE_SPECS = {
    "data": {
        "label": "データ構築", "run": stage_data, "gate": gate_data,
        "check": check_data, "deps": [], "artifacts": split_paths,
    },
    "grp": {
        "label": "順位予測器 (GRP)", "run": stage_grp, "gate": gate_grp,
        "check": check_grp, "deps": [], "artifacts": lambda a: [GRP_PATH],
    },
    "sl": {
        "label": "教師あり学習", "run": stage_sl, "gate": gate_sl,
        "check": check_sl, "deps": ["data"],
        "artifacts": lambda a: [SL_MODEL, SL_FROZEN, SL_METRICS],
        # 注: sl_train_state.pth (再開用) は --force のときに消す
    },
    "agreement": {
        "label": "一致率ベンチマーク", "run": stage_agreement, "gate": gate_agreement,
        "check": check_agreement, "deps": ["data", "sl"],
        "artifacts": lambda a: [AGREEMENT_JSON],
    },
    "probe": {
        "label": "行動プローブ", "run": stage_probe, "gate": gate_probe,
        "check": check_probe, "deps": ["sl"], "artifacts": lambda a: [PROBE_JSON],
    },
    "ppo": {
        "label": "PPO 強化学習", "run": stage_ppo, "gate": None,
        "check": check_ppo, "deps": ["sl", "grp"], "artifacts": lambda a: [],
    },
}
ORDER = ["data", "grp", "sl", "agreement", "probe", "ppo"]


def _mtime(path: str) -> float | None:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def stage_status(name: str, args) -> dict:
    """完了 / 未完了 / 上流が新しいので再実行が必要 を判定する"""
    spec = STAGE_SPECS[name]
    done, reason = spec["check"](args)
    status = {"name": name, "label": spec["label"], "done": done,
              "reason": reason, "stale": False}
    if not done:
        return status

    mine = min(
        (t for t in (_mtime(p) for p in spec["artifacts"](args)) if t is not None),
        default=None,
    )
    if mine is None:
        return status

    for dep in spec["deps"]:
        newest = max(
            (t for t in (_mtime(p) for p in STAGE_SPECS[dep]["artifacts"](args)) if t is not None),
            default=None,
        )
        if newest and newest > mine:
            status["stale"] = True
            status["reason"] = f"上流 [{STAGE_SPECS[dep]['label']}] の方が新しい — 作り直しが必要"
            break
    return status


def print_status(statuses: list[dict]) -> None:
    log("")
    log("-" * 74)
    log(f"{'ステージ':<20}{'状態':<16}備考")
    log("-" * 74)
    for st in statuses:
        if st["name"] == "ppo":
            mark, note = "実行対象", ""
        elif st["stale"]:
            mark, note = "再実行が必要", st["reason"]
        elif st["done"]:
            mark, note = "完了", ""
        else:
            mark, note = "未完了", st["reason"]
        log(f"{st['label']:<20}{mark:<16}{note}")
    log("-" * 74)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--logs", default="data/logs/2024_mjai")
    ap.add_argument("--data", default=DATA_DIR)
    ap.add_argument("--status", action="store_true", help="状態を表示するだけで何も実行しない")
    ap.add_argument("--from", dest="start", choices=ORDER, default=None,
                    help="開始ステージを固定する (既定は自動検出)")
    ap.add_argument("--only", choices=ORDER, default=None)
    ap.add_argument("--with-ppo", action="store_true", help="最後に PPO も起動する")
    ap.add_argument("--force", action="store_true", help="完了済みでもやり直す")
    ap.add_argument("--skip-gates", action="store_true", help="受け入れ判定を飛ばす (非推奨)")

    # --- 規模とハードウェア (既定値は Ryzen 9 9950X3D / 32GB / 16GB VRAM 想定) ---
    ap.add_argument("--max-files", type=int, default=40000, help="使用する牌譜数")
    ap.add_argument("--grp-files", type=int, default=30000)
    ap.add_argument("--data-workers", type=int, default=14)
    ap.add_argument("--sl-workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--accumulation-steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=None,
                    help="エポック数を固定する (既定はサンプル予算から自動計算)")
    ap.add_argument("--max-samples", type=int, default=250_000_000,
                    help="SL で見る総サンプル数の予算")
    ap.add_argument("--val-interval", type=int, default=4000)
    ap.add_argument("--val-samples", type=int, default=60000)
    ap.add_argument("--patience", type=int, default=20,
                    help="検証で改善しない回数の上限 (エポック数ではない)")
    ap.add_argument("--probe-steps", type=int, default=6000)
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    statuses = [stage_status(name, args) for name in ORDER]
    print_status(statuses)
    if args.status:
        return 0

    by_name = {st["name"]: st for st in statuses}

    if args.only:
        todo = [args.only]
    elif args.start:
        todo = ORDER[ORDER.index(args.start):]
    else:
        pending = [
            name for name in ORDER
            if name != "ppo" and (not by_name[name]["done"] or by_name[name]["stale"])
        ]
        if pending:
            todo = ORDER[ORDER.index(pending[0]):]
            log(f"自動検出: [{STAGE_SPECS[pending[0]]['label']}] から再開します")
        else:
            todo = ["ppo"]
            log("自動検出: 前処理はすべて完了しています")

    if not args.with_ppo:
        todo = [s for s in todo if s != "ppo"]
    if not todo:
        log("実行するステージがありません。PPO を始めるには --with-ppo を付けてください。")
        return 0

    log("実行予定: " + " -> ".join(STAGE_SPECS[n]["label"] for n in todo))
    started = time.time()

    for name in todo:
        spec = STAGE_SPECS[name]
        banner(f"[{name}] {spec['label']}")

        status = stage_status(name, args)
        skip = status["done"] and not status["stale"] and not args.force and name != "ppo"
        if name == "sl" and (args.force or status["stale"]) and os.path.exists(SL_RESUME):
            # やり直しを指示されたのに再開ファイルが残っていると、
            # 途中から再開してしまい「やり直し」にならない
            os.remove(SL_RESUME)
            log(f"{SL_RESUME} を削除しました (最初から学習し直します)")
        if skip:
            log("完了済みのためスキップします  (--force で作り直せます)")
        else:
            if status["reason"]:
                log(f"理由: {status['reason']}")
            stage_started = time.time()
            try:
                spec["run"](args)
            except GateFailure as exc:
                log("")
                log(f"[失敗] ステージ [{name}]: {exc}")
                return 1
            except KeyboardInterrupt:
                log("")
                log("中断されました。次回はこの続きから自動で再開します。")
                return 130
            log(f"所要 {time.time() - stage_started:.0f}s")

        if spec["gate"] and not args.skip_gates:
            log(f"-- 受け入れ判定 [{name}] --")
            try:
                spec["gate"](args)
            except GateFailure as exc:
                log("")
                log(f"[受け入れ判定に失敗] {name}")
                log("")
                log(str(exc))
                log("")
                log("パイプラインを停止します。上の指摘を直してから再実行してください。")
                return 1
            except (OSError, KeyError, ValueError) as exc:
                log("")
                log(f"[受け入れ判定を実行できませんでした] {name}: {exc}")
                return 1

    banner(f"完了 (総所要 {time.time() - started:.0f}s)")
    if "ppo" not in todo:
        log("PPO はまだ起動していません。開始するには:")
        log("    python run_pipeline.py --with-ppo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
