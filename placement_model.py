"""
終局順位予測器 (Global Reward Prediction, GRP)

注意: ファイル名を grp.py にしてはいけない。`grp` は Python 標準ライブラリの
モジュール名 (Unix のグループデータベース) で、tarfile が import するため、
同名のファイルを置くと torch の import が循環参照で壊れる。

【なぜ必要か】
麻雀の目的関数は「順位」であって「素点」ではない。
しかし従来の報酬は局収支をそのまま使っていたため、

  * 東1局に 2000 点あがる
  * オーラス3着目で 2000 点あがって2着に浮上する

がまったく同じ報酬になっていた。これでは押し引き・着順打法が原理的に学習できない。

GRP は「現在の点棒状況から、最終順位の分布」を予測する小さなネットワークで、
本体の方策ネットワークとは独立している (アーキテクチャ凍結の制約は本体に対するもの)。
これを使うと 1 局の報酬を

    reward = EV_順位点(局後の状況) - EV_順位点(局前の状況)

と定義できる。この報酬は全局にわたって telescope するので、
合計は必ず「最終順位点 - 初期期待値」に一致する。
つまり **順位という真の目的関数を、局ごとの密な報酬に正しく分解** できる。
(Mortal の grp と同じ考え方)

学習データは牌譜から直接取れる: 各局開始時の点棒状況と、その対局の最終順位。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

from mjai_parser import FINAL_PLACEMENT_POINTS, load_events

FEATURE_DIM = 21
GRP_WEIGHTS_PATH = "placement_model.pth"
WIND_MAP = {"E": 0, "S": 1, "W": 2, "N": 3}


def _use_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def final_rank(scores, seat: int) -> int:
    """0 起点の順位。同点は起家に近い席 (席番号が小さい方) を上位とする。"""
    return sum(
        1
        for i, score in enumerate(scores)
        if score > scores[seat] or (score == scores[seat] and i < seat)
    )


def build_features(scores, seat: int, bakaze: int, kyoku: int, honba: int,
                   kyotaku: int, oya: int) -> np.ndarray:
    """
    ある席から見た局面の特徴 (21 次元)。
    席を回転させて「自分が常に index 0」になるようにするので、
    ネットワークは席番号ではなく相対的な点棒状況を学習する。
    """
    features = np.zeros(FEATURE_DIM, dtype=np.float32)
    rotated = [float(scores[(seat + i) % 4]) for i in range(4)]

    # 0-3: 各家の持ち点 (自分から順に相対座席順)
    for i in range(4):
        features[i] = (rotated[i] - 25000.0) / 25000.0
    # 4-7: 自分との点差
    for i in range(4):
        features[4 + i] = (rotated[i] - rotated[0]) / 25000.0
    # 8: 自分がトップと何点離れているか (負なら自分がトップ)
    features[8] = (max(rotated) - rotated[0]) / 25000.0
    # 9: 自分がラスと何点離れているか
    features[9] = (rotated[0] - min(rotated)) / 25000.0
    # 10-11: 場風と局数
    features[10] = bakaze / 2.0
    features[11] = kyoku / 4.0
    # 12: 進行度 (東1=0.0, 南4=1.0)。残り局数がそのまま逆転可能性を決める
    features[12] = min(1.0, (bakaze * 4 + (kyoku - 1)) / 7.0)
    # 13-14: 本場・供託
    features[13] = min(honba / 10.0, 1.0)
    features[14] = min(kyotaku / 5.0, 1.0)
    # 15-18: 親が誰か (相対座席の one-hot)
    features[15 + (oya - seat) % 4] = 1.0
    # 19: 自分が親か
    features[19] = 1.0 if oya == seat else 0.0
    # 20: オーラスか
    features[20] = 1.0 if (bakaze == 1 and kyoku == 4) else 0.0
    return features


class GlobalRewardPredictor(nn.Module):
    """点棒状況 -> 最終順位の分布 (4 次元)"""

    def __init__(self, hidden: int = 256, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = FEATURE_DIM
        for _ in range(depth):
            layers += [nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True)]
            in_dim = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, 4)

    def forward(self, x):
        return self.head(self.body(x))

    @torch.no_grad()
    def placement_ev(self, features: torch.Tensor, uma: torch.Tensor) -> torch.Tensor:
        """順位分布の期待順位点を返す"""
        probs = torch.softmax(self.forward(features), dim=-1)
        return (probs * uma).sum(dim=-1)


class GRPEvaluator:
    """学習済み GRP を使って局面の期待順位点を返す軽量ラッパー (worker から使う)"""

    def __init__(self, weights_path: str = GRP_WEIGHTS_PATH, device: str = "cpu"):
        payload = torch.load(weights_path, map_location=device, weights_only=False)
        self.model = GlobalRewardPredictor(
            hidden=payload.get("hidden", 256), depth=payload.get("depth", 3)
        )
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.uma = torch.tensor(payload.get("uma", FINAL_PLACEMENT_POINTS), dtype=torch.float32)

    @torch.no_grad()
    def expected_placement(self, scores, seat: int, bakaze: int, kyoku: int,
                           honba: int, kyotaku: int, oya: int) -> float:
        features = build_features(scores, seat, bakaze, kyoku, honba, kyotaku, oya)
        x = torch.from_numpy(features).unsqueeze(0)
        return float(self.model.placement_ev(x, self.uma)[0])

    @torch.no_grad()
    def placement_probs(self, scores, seat: int, bakaze: int, kyoku: int,
                        honba: int, kyotaku: int, oya: int) -> np.ndarray:
        features = build_features(scores, seat, bakaze, kyoku, honba, kyotaku, oya)
        x = torch.from_numpy(features).unsqueeze(0)
        return torch.softmax(self.model(x), dim=-1)[0].numpy()


# ==========================================================================
# 学習データの抽出 (牌譜から局開始時の状況と最終順位を集める)
# ==========================================================================
def extract_from_replay(path: str):
    """1 対局から (特徴, 最終順位) のペアを取り出す。局数 x 4 席ぶん。"""
    events = load_events(path)
    boundaries = []
    scores = [25000] * 4

    for event in events:
        etype = event.get("type")
        if etype == "start_kyoku":
            scores = list(event.get("scores", [25000] * 4))
            boundaries.append(
                {
                    "scores": list(scores),
                    "bakaze": WIND_MAP.get(event.get("bakaze", "E"), 0),
                    "kyoku": event.get("kyoku", 1),
                    "honba": event.get("honba", 0),
                    "kyotaku": event.get("kyotaku", 0),
                    "oya": event.get("oya", 0),
                }
            )
        elif etype in ("hora", "ryukyoku"):
            deltas = event.get("deltas", [0, 0, 0, 0])
            scores = [s + d for s, d in zip(scores, deltas)]

    if not boundaries:
        return [], []

    final_scores = scores
    features, labels = [], []
    for state in boundaries:
        for seat in range(4):
            features.append(
                build_features(
                    state["scores"], seat, state["bakaze"], state["kyoku"],
                    state["honba"], state["kyotaku"], state["oya"],
                )
            )
            labels.append(final_rank(final_scores, seat))
    return features, labels


def build_dataset(log_dir: str, max_files: int | None, seed: int = 20260818):
    files = sorted(glob.glob(os.path.join(log_dir, "**", "*.mjson"), recursive=True))
    rng = np.random.default_rng(seed)
    files = [files[i] for i in rng.permutation(len(files))]
    if max_files:
        files = files[:max_files]

    all_features, all_labels = [], []
    failures = 0
    for i, path in enumerate(files):
        try:
            features, labels = extract_from_replay(path)
        except Exception:
            failures += 1
            continue
        all_features.extend(features)
        all_labels.extend(labels)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(files)} 対局  サンプル {len(all_labels):,}")
    print(f"[抽出完了] {len(files)} 対局 -> {len(all_labels):,} サンプル (失敗 {failures})")
    return np.stack(all_features), np.array(all_labels, dtype=np.int64)


# ==========================================================================
# 学習
# ==========================================================================
def train_grp(log_dir="data/logs/2024_mjai", max_files=30000, epochs=8, batch_size=4096,
              lr=1e-3, hidden=256, depth=3, out_path=GRP_WEIGHTS_PATH, seed=20260818):
    torch.manual_seed(seed)
    features, labels = build_dataset(log_dir, max_files, seed=seed)

    n_val = max(1, int(len(labels) * 0.05))
    x_train = torch.from_numpy(features[:-n_val])
    y_train = torch.from_numpy(labels[:-n_val])
    x_val = torch.from_numpy(features[-n_val:])
    y_val = torch.from_numpy(labels[-n_val:])
    print(f"train {len(y_train):,} / val {len(y_val):,}")

    model = GlobalRewardPredictor(hidden=hidden, depth=depth)
    print(f"パラメータ数: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    uma = torch.tensor(FINAL_PLACEMENT_POINTS, dtype=torch.float32)

    best = float("inf")
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(y_train))
        total, n_batches = 0.0, 0
        start = time.time()
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            logits = model(x_train[idx])
            loss = nn.functional.cross_entropy(logits, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss)
            n_batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_loss = float(nn.functional.cross_entropy(val_logits, y_val))
            acc = float((val_logits.argmax(dim=-1) == y_val).float().mean())
            probs = torch.softmax(val_logits, dim=-1)
            ev = (probs * uma).sum(dim=-1)
            actual = uma[y_val]
            ev_mae = float((ev - actual).abs().mean())
            # 参考: 常に一様分布 (=情報なし) と比べてどれだけ良いか
            baseline_mae = float((torch.full_like(actual, float(uma.mean())) - actual).abs().mean())

        print(
            f"epoch {epoch + 1}/{epochs}  train={total / max(1, n_batches):.4f}  "
            f"val={val_loss:.4f}  順位的中率={acc:.3f}  "
            f"EV MAE={ev_mae:.4f} (無情報 {baseline_mae:.4f})  {time.time() - start:.1f}s"
        )
        if val_loss < best:
            best = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "hidden": hidden,
                    "depth": depth,
                    "uma": list(FINAL_PLACEMENT_POINTS),
                    "feature_dim": FEATURE_DIM,
                    "val_loss": val_loss,
                    "val_rank_acc": acc,
                    "val_ev_mae": ev_mae,
                },
                out_path,
            )
    print(f"[完了] {out_path} に保存しました (best val_loss={best:.4f})")

    # 健全性チェック: 東1局の全員同点なら EV はほぼ等しく、平均は 0 付近になるはず
    evaluator = GRPEvaluator(out_path)
    even = [evaluator.expected_placement([25000] * 4, s, 0, 1, 0, 0, 0) for s in range(4)]
    print(f"東1局・全員 25000 点での期待順位点: {[round(v, 3) for v in even]}")
    lead = evaluator.expected_placement([50000, 16000, 17000, 17000], 0, 1, 4, 0, 0, 0)
    trail = evaluator.expected_placement([16000, 50000, 17000, 17000], 0, 1, 4, 0, 0, 0)
    print(f"オーラス 5万点トップ: {lead:+.3f}   オーラス 1.6万点ラス: {trail:+.3f}")
    return out_path


if __name__ == "__main__":
    _use_utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="data/logs/2024_mjai")
    ap.add_argument("--max-files", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--out", default=GRP_WEIGHTS_PATH)
    args = ap.parse_args()
    path = train_grp(
        log_dir=args.logs, max_files=args.max_files, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, hidden=args.hidden,
        depth=args.depth, out_path=args.out,
    )
    with open("grp_metrics.json", "w", encoding="utf-8") as fh:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        json.dump(
            {k: payload[k] for k in ("val_loss", "val_rank_acc", "val_ev_mae")}, fh, indent=2
        )
