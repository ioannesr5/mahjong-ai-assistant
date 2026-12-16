"""
鳳凰卓プレイヤーとの一致率ベンチマーク (Agreement with houou-level humans)

【なぜこれを最初にやるのか】
自己対局の平均順位は「自分の血統の中で相対的にどうか」しか教えてくれない。
外部 AI を対戦相手として持ち込むには対局プロトコルの統合が必要で、コストが高い。

一方こちらは **対戦相手を一切必要としない**。
学習にも調整にも一度も使っていない test スプリット (鳳凰卓の実戦譜) の各決定点で、
モデルの選択が実際の人間の選択とどれだけ一致するかを測る。
これは絶対指標であり、再現可能で、数分で終わる。

出力する指標:
  * 決定タイプ別 (打牌 / 鳴き応答 / 立直宣言) の top-1 / top-3 一致率
  * 人間の選択に対する負の対数尤度 (モデル間の比較に使える連続量)
  * 局面フェーズ別 (序盤 / 中盤 / 終盤) とオーラス限定の一致率
  * 行動スタイルの比較: 人間とモデルの鳴き率・立直率を同一局面で比べる

usage:
    python benchmark_agreement.py --data data_v4 --model sl_baseline_frozen.pth
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import actions as A
from feature_extractor import DECISION_DISCARD, DECISION_RESPONSE, DECISION_RIICHI
from models import SmartMahjongMultiTaskNet, build_model_from_config, infer_arch_config, masked_log_probs
from supervised_trainer import MahjongSupervisedDataset

# state_ctx はチャネル 211..220 のスカラーを並べたもの (state_codec 参照)
CTX_TILES_LEFT = 4  # チャネル 215: 残り牌数 / 70
CTX_IS_ALL_LAST = 9  # チャネル 220

DECISION_NAMES = {
    DECISION_DISCARD: "打牌",
    DECISION_RESPONSE: "鳴き応答",
    DECISION_RIICHI: "立直宣言",
}


def _use_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def phase_of(tiles_left_ratio: float) -> str:
    """残り牌数から局面フェーズを決める (1.0 = 配牌直後, 0.0 = 海底)"""
    if tiles_left_ratio > 2 / 3:
        return "序盤"
    if tiles_left_ratio > 1 / 3:
        return "中盤"
    return "終盤"


class AgreementReport:
    def __init__(self):
        self.total = Counter()
        self.top1 = Counter()
        self.top3 = Counter()
        self.nll_sum = defaultdict(float)
        # 行動スタイル: 人間 / モデルがその行動を選んだ回数
        self.human_choice = Counter()
        self.model_choice = Counter()

    def add(self, key, correct1: bool, correct3: bool, nll: float):
        self.total[key] += 1
        self.top1[key] += int(correct1)
        self.top3[key] += int(correct3)
        self.nll_sum[key] += nll

    def rows(self):
        for key in sorted(self.total, key=str):
            n = self.total[key]
            yield key, n, self.top1[key] / n, self.top3[key] / n, self.nll_sum[key] / n


def evaluate(data_dir: str, model_path: str, split: str = "test", limit: int | None = None,
             batch_size: int = 256, num_workers: int = 4, device_str: str = "auto") -> dict:
    if device_str == "auto":
        try:
            import torch_directml

            device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
        except ImportError:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    path = os.path.join(data_dir, f"{split}_dataset.h5")
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} が見つかりません。先に data_builder.py を実行してください。\n"
            "test スプリットは学習にも調整にも一度も使っていないデータです。"
        )
    dataset = MahjongSupervisedDataset(path, is_train=False)
    print(f"評価データ: {path}  {len(dataset):,} サンプル")
    print(f"  feature_version={dataset.attrs.get('feature_version')}")

    if limit and limit < len(dataset):
        dataset = torch.utils.data.Subset(dataset, range(limit))
        print(f"  -> 先頭 {limit:,} サンプルに限定")

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict", payload.get("model", payload))
    arch = infer_arch_config(state)
    model = build_model_from_config(arch).to(device)
    model.load_state_dict(state)
    model.eval()

    by_type = AgreementReport()
    by_phase = AgreementReport()
    by_all_last = AgreementReport()
    overall = AgreementReport()
    style_human = Counter()
    style_model = Counter()
    style_total = Counter()

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{split} 評価"):
            state_2d = batch["state_2d"].to(device)
            cond_vec = batch["cond_vec"].to(device)
            seq_hist = batch["seq_hist"].to(device)
            legal = batch["legal_mask"].to(device)
            target = batch["target_action"].to(device)

            logits, *_ = model(state_2d, cond_vec, seq_hist, rl_mode=True)
            masked = logits + (1.0 - legal) * -1e9
            log_probs = torch.nn.functional.log_softmax(masked.float(), dim=-1)

            k = min(3, log_probs.size(-1))
            top = log_probs.topk(k, dim=-1).indices.cpu()
            nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1).cpu().numpy()
            target_cpu = target.cpu()
            pred = top[:, 0]

            dtypes = batch["decision_type"].numpy()
            if batch["state_2d"].shape[1] == 130:
                tiles_left = batch["cond_vec"][:, 10].numpy()
                all_last = batch["cond_vec"][:, 11].numpy()
            else:
                # チャネル 215 = 残り牌数 / 70、220 = オーラスか (4x9 全面に同じ値)
                tiles_left = batch["state_2d"][:, 215, 0, 0].numpy()
                all_last = batch["state_2d"][:, 220, 0, 0].numpy()

            for i in range(len(target_cpu)):
                hit1 = bool(pred[i] == target_cpu[i])
                hit3 = bool((top[i] == target_cpu[i]).any())
                loss = float(nll[i])
                dtype = int(dtypes[i])

                overall.add("全体", hit1, hit3, loss)
                by_type.add(DECISION_NAMES.get(dtype, str(dtype)), hit1, hit3, loss)
                by_phase.add(phase_of(float(tiles_left[i])), hit1, hit3, loss)
                by_all_last.add(
                    "オーラス" if all_last[i] > 0.5 else "それ以外", hit1, hit3, loss
                )

                # 行動スタイル: 同じ局面で人間とモデルがどれだけ鳴く / 立直するか
                human, chosen = int(target_cpu[i]), int(pred[i])
                if dtype == DECISION_RESPONSE:
                    style_total["鳴き機会"] += 1
                    style_human["鳴き"] += int(human in A.CALL_ACTIONS)
                    style_model["鳴き"] += int(chosen in A.CALL_ACTIONS)
                elif dtype == DECISION_RIICHI:
                    style_total["立直機会"] += 1
                    style_human["立直"] += int(human == A.RIICHI)
                    style_model["立直"] += int(chosen == A.RIICHI)

    def dump(title: str, report: AgreementReport):
        print(f"\n--- {title} ---")
        print(f"{'区分':<12}{'件数':>10}{'top-1':>9}{'top-3':>9}{'NLL':>9}")
        for key, n, t1, t3, loss in report.rows():
            print(f"{key!s:<12}{n:>10,}{t1:>9.3f}{t3:>9.3f}{loss:>9.3f}")

    dump("全体", overall)
    dump("決定タイプ別", by_type)
    dump("局面フェーズ別", by_phase)
    dump("オーラスかどうか", by_all_last)

    print("\n--- 行動スタイルの比較 (同一局面での選択率) ---")
    print(f"{'行動':<10}{'機会':>10}{'人間':>9}{'モデル':>9}")
    for label, opportunities in (("鳴き", "鳴き機会"), ("立直", "立直機会")):
        n = style_total[opportunities]
        if n:
            print(
                f"{label:<10}{n:>10,}{style_human[label] / n:>9.3f}{style_model[label] / n:>9.3f}"
            )

    result = {
        "split": split,
        "model": model_path,
        "samples": int(overall.total["全体"]),
        "top1": overall.top1["全体"] / max(1, overall.total["全体"]),
        "top3": overall.top3["全体"] / max(1, overall.total["全体"]),
        "nll": overall.nll_sum["全体"] / max(1, overall.total["全体"]),
        "by_decision_type": {
            key: {"n": n, "top1": t1, "top3": t3, "nll": loss}
            for key, n, t1, t3, loss in by_type.rows()
        },
        "by_phase": {
            key: {"n": n, "top1": t1} for key, n, t1, _t3, _loss in by_phase.rows()
        },
        "by_all_last": {
            key: {"n": n, "top1": t1} for key, n, t1, _t3, _loss in by_all_last.rows()
        },
        "style": {
            label: {
                "opportunities": style_total[opportunities],
                "human_rate": style_human[label] / max(1, style_total[opportunities]),
                "model_rate": style_model[label] / max(1, style_total[opportunities]),
            }
            for label, opportunities in (("鳴き", "鳴き機会"), ("立直", "立直機会"))
        },
    }

    print("\n--- 参考: 鳳凰卓の人間の実測レンジ ---")
    print("  打牌 top-1 が 0.60 未満なら、特徴かラベルにまだ問題がある可能性が高い")
    print("  鳴き率・立直率がモデルと人間で 2 倍以上ずれていたら、負例が効いていない")
    return result


if __name__ == "__main__":
    _use_utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_v4")
    ap.add_argument("--model", default="sl_baseline_frozen.pth")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--limit", type=int, default=None, help="評価するサンプル数の上限")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="agreement_report.json")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(
            f"モデル {args.model} が見つかりません。\n"
            "先に supervised_trainer.py で学習してください。"
        )

    report = evaluate(
        args.data, args.model, split=args.split, limit=args.limit,
        batch_size=args.batch_size, num_workers=args.num_workers, device_str=args.device,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\n[保存] {args.out}")
