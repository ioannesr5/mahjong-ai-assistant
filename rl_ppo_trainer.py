import argparse
import csv
import gc
import glob
import os
import random
import re
import sys
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
from torch import multiprocessing as mp
from torch import nn
from tqdm import tqdm

import actions as A
import suit_symmetry
from mahjong_env import MultiAgentMahjongEnvWrapper
from models import (
    DirectMLSafeAdamW,
    SmartMahjongMultiTaskNet,
    directml_safe_bce_with_logits,
    directml_safe_huber,
    directml_safe_masked_sample,
    masked_log_probs,
)
from placement_model import GRP_WEIGHTS_PATH, GRPEvaluator
from reward import (
    COMPONENTS,
    RewardConfig,
    RewardDecomposition,
    grp_hand_reward,
    hanchan_rank_bonus,
    rank_of,
    ukeire_count,
)


def _use_utf8_stdout() -> None:
    """Windows の既定コンソール (cp932/gbk) で日本語ログが落ちないようにする"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


_use_utf8_stdout()

# 【環境変数で渡す理由 2026-08-31】評価の実体は Windows の spawn で起動した
# 16 本の子で、関数の引数を増やすと親 -> worker -> impl の 3 段すべてを
# 書き換えることになる。spawn の子はこのモジュールを読み直すので、
# 環境変数はそのまま伝わる。既定は無効なので、渡さない限り従来と 1 ビットも変わらない。
_SUIT_SYMMETRIZE = os.environ.get("SUIT_SYMMETRIZE", "") == "1"


# 報酬成分を個別に記録する (旧: 1 つのスカラーしか無く、学習を動かしている要因を切り分けられなかった)
TRAIN_LOG_HEADER = [
    "Iteration", "Phase", "Loss", "Reward", "Entropy", "WinRate", "DealInRate", "MeanShantenRed",
    *[f"R_{name}" for name in COMPONENTS],
]


class TrainingLogger:
    """
    CSVベースの永続化ロガー（断点続行時のデータ重複・不整合を防止する自動切り詰め・同期機能付き）
    """

    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.train_log_path = os.path.join(log_dir, "rl_train_log.csv")
        self.eval_log_path = os.path.join(log_dir, "rl_eval_log.csv")

        # 訓練ログのヘッダー初期化（監視メトリクスを追加）
        if not os.path.exists(self.train_log_path):
            with open(self.train_log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    TRAIN_LOG_HEADER
                )

        # 評価ログのヘッダー初期化
        if not os.path.exists(self.eval_log_path):
            with open(self.eval_log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["Iteration", "Phase", "AvgRank", "AvgNet", "WinRate", "DealInRate"])

    def truncate_after(self, start_it: int):
        """
        断点続行（レジューム）時、再開イテレーション (start_it) より後の古い重複レコードを自動削除し、ログの単調性を維持する
        """
        if start_it < 0:
            return

        for path, header in [
            (
                self.train_log_path,
                TRAIN_LOG_HEADER,
            ),
            (
                self.eval_log_path,
                ["Iteration", "Phase", "AvgRank", "AvgNet", "WinRate", "DealInRate"],
            ),
        ]:
            if not os.path.exists(path):
                continue
            try:
                valid_rows = []
                with open(path, newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    file_header = next(reader, None)
                    if file_header:
                        for row in reader:
                            if not row:
                                continue
                            try:
                                row_it = int(row[0])
                                if row_it <= start_it:
                                    valid_rows.append(row)
                            except (ValueError, IndexError):
                                pass

                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(valid_rows)
            except Exception as e:
                print(f"⚠️ [Logger Warning] {path} のログ整理中にエラーが発生しました: {e}")

    def log_train(self, it, phase, loss, reward, entropy, win_r, deal_r, shanten_red, parts=None):
        parts = parts or {}
        with open(self.train_log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    it,
                    phase,
                    f"{loss:.4f}",
                    f"{reward:.4f}",
                    f"{entropy:.4f}",
                    f"{win_r:.4f}",
                    f"{deal_r:.4f}",
                    f"{shanten_red:.4f}",
                    *[f"{parts.get(name, 0.0):.4f}" for name in COMPONENTS],
                ]
            )

    def log_eval(self, it, phase, rank, net, win_r, deal_r):
        with open(self.eval_log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([it, phase, f"{rank:.3f}", f"{net:.1f}", f"{win_r:.4f}", f"{deal_r:.4f}"])


CHECKPOINT_FORMAT = 2  # 1 = 生の state_dict、2 = 学習状態を含む辞書


def build_checkpoint(model, trainer, phase, iteration, reward_config, extra=None):
    """
    【修正】旧実装は model.state_dict() だけを保存していたため
      * optimizer / scheduler / phase / kl_beta が失われ、再開のたびに学習が不連続になる
      * TRUE_BEST (ファイル名に _iter が無い) から再開すると it が 0 に戻り、
        直後の logger.truncate_after(0) が CSV 全体を消し飛ばす
      * どの報酬設定・どの seed で得た重みか後から辿れない
    という問題があった。学習状態を丸ごと保存する。
    """
    return {
        "format": CHECKPOINT_FORMAT,
        "model": model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "phase": phase,
        "iteration": iteration,
        "kl_beta": trainer.kl_beta,
        "gamma": trainer.gamma,
        "reward_config": reward_config.as_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        **(extra or {}),
    }


def extract_model_state(payload):
    """新旧どちらの形式のチェックポイントからでもモデル重みを取り出す"""
    if isinstance(payload, dict) and "model" in payload and "format" in payload:
        return payload["model"]
    return payload


def restore_training_state(payload, trainer):
    """辞書形式なら optimizer / kl_beta / RNG も復元し、再開イテレーションを返す"""
    if not (isinstance(payload, dict) and payload.get("format") == CHECKPOINT_FORMAT):
        return None
    try:
        trainer.optimizer.load_state_dict(payload["optimizer"])
    except (ValueError, KeyError) as exc:
        print(f" -> [Warn] optimizer 状態の復元に失敗しました ({exc})。初期状態から続行します")
    trainer.kl_beta = payload.get("kl_beta", trainer.kl_beta)
    if "torch_rng" in payload:
        torch.set_rng_state(payload["torch_rng"])
    if "numpy_rng" in payload:
        np.random.set_state(payload["numpy_rng"])
    if "python_rng" in payload:
        random.setstate(payload["python_rng"])
    return payload.get("iteration")


class CheckpointManager:
    """
    チェックポイントおよびファイルローテーション管理モジュール
    """

    def __init__(self, max_keep=3):
        self.max_keep = max_keep

    def safe_save(self, state_dict, filepath):
        temp_path = filepath + ".tmp"
        torch.save(state_dict, temp_path)
        os.replace(temp_path, filepath)

    def save_with_rotation(self, state_dict, prefix, current_phase, iteration):
        filename = f"{prefix}_phase{current_phase}_iter{iteration}.pth"
        self.safe_save(state_dict, filename)

        pattern = f"{prefix}_phase{current_phase}_iter*.pth"
        files = glob.glob(pattern)
        files.sort(key=os.path.getmtime, reverse=True)

        for f in files[self.max_keep :]:
            try:
                os.remove(f)
            except OSError:
                pass


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# ==========================================
# 1. カスタムオプティマイザ (DirectML Safe AdamW)
# ==========================================
# ==========================================
# 2. ネットワーク構成要素 (SmartMahjongMultiTaskNet V2)
# ==========================================
def diagnose_policy_head(sd, dead_ratio=0.5):
    """
    policy_out の各行の重みノルムを見て「一度も学習されていない行」を検出する。
    打牌行 (0..33) の中央値の dead_ratio 倍を下回る行を死行とみなす。

    かつてこのプロジェクトは、SL データセットに reach / hora / pass サンプルが
    一切含まれていなかったせいで立直・ロン・ツモ・パスの出力行が未学習のまま死んでおり、
    「和了できる場面でパスする」「鳴ける場面で必ず鳴く」退化方策になっていた。
    同じことが再発していないかを起動時に必ず確認する。
    """
    weight = sd["policy_out.weight"].float()
    norms = weight.norm(dim=1)
    reference = float(norms[A.DISCARD_START : A.DISCARD_END].median())
    threshold = reference * dead_ratio
    dead = [i for i in range(weight.shape[0]) if float(norms[i]) < threshold]
    return dead, reference, threshold


def infer_net_config(state):
    """重みの形から、そのチェックポイントを載せるモデルの構成を読み取る。

    【なぜ要るか 2026-09-06】--eval-only は既定の旗でモデルを組んでいた
    (value_classes=1 / 補助頭なし)。第十八段の再学習 (v4) は
    value_classes=4 + aux_dealin + aux_outcome なので、そのままでは
    strict の load_state_dict が落ちて評価できない。

    人が旗を並べて渡す形にはしない。取り違えたまま strict=False で読むと
    **黙って一部の重みが初期値のまま**になり、意味の無い対局結果が出る。
    重みそのものから決めれば取り違えようがなく、strict のまま読めたことが
    構成が正しいことの証拠になる (compare_checkpoints.py と同じ考え方)。
    """
    return dict(
        value_classes=int(state["value_head.weight"].shape[0]),
        spatial_heads=any(k.startswith("tile_ctx.") for k in state),
        dealin_head=any(k.startswith("aux_dealin.") for k in state),
        outcome_head=any(k.startswith("aux_outcome.") for k in state),
    )


def load_policy_state(path):
    """
    チェックポイントからモデル重みを取り出す。

    旧 47 次元 (pymahjong v1.0 のアクション空間) のチェックポイントは
    ラベルが壊れたデータセットで学習されたものなので、黙って移行せずに拒否する。
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = extract_model_state(payload)
    actions_dim = state["policy_out.weight"].shape[0]
    if actions_dim != A.N_ACTIONS:
        raise SystemExit(
            f"{path} のアクション次元は {actions_dim} で、現行の {A.N_ACTIONS} と一致しません。\n"
            "これは旧データセット (字牌が全て 1m として解析され、立直/和了/パスの\n"
            "サンプルが 1 件も無い) で学習された重みです。\n"
            "data_builder.py でデータを作り直し、supervised_trainer.py で学習し直してください。"
        )
    return payload, state



# 【danger を尖らせる 2026-08-30】既定の 0 では何も起きない (従来と同じ)。
# DANGER_SHARPEN_K=8 なら、聴牌と判定された家について danger 上位 8 牌を
# DANGER_SHARPEN_VAL (既定 0.8) に立て、残りを 0 にする。
# 第十段の結論: 順位を決めているのは AUC ではなく分布の形である。
_SHARPEN_K = int(os.environ.get("DANGER_SHARPEN_K", "0"))
_SHARPEN_VAL = float(os.environ.get("DANGER_SHARPEN_VAL", "0.8"))
_SHARPEN_TENPAI_TH = float(os.environ.get("DANGER_SHARPEN_TENPAI_TH", "0.5"))


class PolicyInferenceWrapper(nn.Module):
    """方策の推論。danger_lambda > 0 なら打牌の logit を危険度で引く。

    【なぜここに入れるか 2026-08-27】
    評価は worker プロセスに state_dict だけを渡して向こうで組み立て直す。
    だから外側でモデルを包んでも worker には届かない。補正は
    この wrapper の中でやるしかない。

    【何をしているか】
    danger 頭は 102 = 3 家 x 34 牌 で「その牌がその家に刺さる度合い」を出す。
    牌ごとに 3 家ぶん足したものが「その牌の危険」。それを打牌の logit から
    lambda 倍だけ引く。つまり pi_new(a|s) ∝ pi_SL(a|s) * exp(-lambda * danger(s,a))。

    事後の結果ではなく **打つ瞬間に分かる予測** で補正するのが要点。
    delta のような事後指標で重み付けすると結果論になり、AWR 2 ラウンドは
    それで失敗した。
    """

    # 【門 (gate) 2026-08-27】lambda を一律にかけると和了率まで落ちる。実測 (lambda=20):
    #   放銃率 15.66% -> 13.95% (-1.71pt)  だが 和了率 23.37% -> 22.02% (-1.35pt)
    #   差し引き 平均順位 2.4709 -> 2.52 で悪化した。
    # 危険を避けること自体は効いているのに、誰も聴牌していない場面でも
    # 降りてしまうのが損。tenpai 頭 (他家 3 人の聴牌フラグ) で門を作る:
    #   lambda_eff(s) = lambda_0 * max_i P(他家 i が聴牌)
    # 聴牌者が居なさそうなら補正は実質 0 になり、方策は素の SL のまま。

    def __init__(self, model, danger_lambda: float = 0.0, gate: str = "none",
                 riichi_bias: float = 0.0, call_bias: float = 0.0,
                 gate_threshold: float = 0.5):
        super().__init__()
        self.model = model
        self.danger_lambda = float(danger_lambda)
        self.gate = gate
        self.gate_threshold = float(gate_threshold)
        # 定数の偏りは 54 次元の buffer 1 本にまとめる。jit.trace を通すので
        # 索引代入ではなく、作り置きしたベクトルを足す形にする。
        bias = torch.zeros(A.N_ACTIONS, dtype=torch.float32)
        bias[A.RIICHI] = float(riichi_bias)
        for i in range(A.CHI_START, A.KAN_END):
            bias[i] = float(call_bias)
        self.register_buffer("action_bias", bias)
        self.has_bias = bool(riichi_bias != 0.0 or call_bias != 0.0)

    def forward(self, state_2d, cond_vec, seq_hist):
        p_out, v_head, tenpai, danger, _ = self.model(state_2d, cond_vec, seq_hist, True)
        if self.danger_lambda > 0.0:
            if _SHARPEN_K > 0:
                # 順序は頭のものを使い、形だけオラクル風 (疎で確信がある) にする。
                # jit.trace を通すので topk と scatter で書く (索引代入は不可)。
                _d3 = torch.sigmoid(danger.float()).reshape(danger.shape[0], 3, 34)
                _tp3 = torch.sigmoid(tenpai.float())
                _, _ti = torch.topk(_d3, _SHARPEN_K, dim=2)
                _m = torch.zeros_like(_d3).scatter(2, _ti, 1.0)
                _g = (_tp3 > _SHARPEN_TENPAI_TH).to(_d3.dtype).unsqueeze(2)
                d34 = (_m * _g * _SHARPEN_VAL).sum(1)
            else:
                d34 = torch.sigmoid(danger.float()).reshape(danger.shape[0], 3, 34).sum(1)
            lam = torch.full((p_out.shape[0], 1), self.danger_lambda,
                             device=p_out.device, dtype=p_out.dtype)
            if self.gate == "tenpai":
                g = torch.sigmoid(tenpai.float()).max(dim=1, keepdim=True)[0]
                lam = lam * g.to(p_out.dtype)
            elif self.gate == "value":
                # 【双方向 2026-08-27】一方向の lambda は「降りる」しかできない。
                # danger 補正を 3 通りの強さで測ったところ順位は単調に悪化した
                # (2.4709 -> 2.52 -> 2.5267 -> 2.65)。放銃率は 15.66% -> 9.14% まで
                # 下がるのに負ける。麻雀は零和なので、降りているあいだにも
                # 他家は和了る。守って浮いた点は、攻めずに失う点を埋められない。
                #
                # つまり SL の攻守の釣り合いは既に局所最適の近くにあり、
                # どちら向きであれ一律にずらせば悪くなる。勝つには
                # **局面によって釣り合いを変える** しかない。
                #
                # V(s) は順位点との相関が 0.554 で「今の情勢」を映す。
                #   V 高い (リードしている) -> lambda 正 -> 締める
                #   V 低い (負けている)     -> lambda 負 -> 押す
                # tanh で押し引きの強さを [-1, 1] に収める。
                lam = lam * torch.tanh(v_head.float().reshape(-1, 1)).to(p_out.dtype)
            elif self.gate == "turn":
                # cond_vec[14] = tiles_left/70。局が進むほど 1 に近づく進行度を作り、
                # それに比例して補正を強める。序盤は実質 0 になる。
                prog = (1.0 - cond_vec[:, 14:15].float()).clamp(0.0, 1.0)
                lam = lam * prog.to(p_out.dtype)
            elif self.gate == "turn_hard":
                # 閾値を越えてから一気に掛ける。turn (比例) との差を見るため。
                prog = (1.0 - cond_vec[:, 14:15].float())
                lam = lam * (prog > self.gate_threshold).to(p_out.dtype)
            # 【赤 5 の抜けを直す 2026-08-28】34..36 は DISCARD_RED_5M/5P/5S で、
            # 牌としては 5m/5p/5s (index 4/13/22)。ここを 0 で埋めていたため
            # 赤 5 を切るときだけ danger 罰が掛からず、補正が赤 5 を切る方向に
            # わずかに偏っていた。同じ牌の危険度を写す。
            d34 = d34.to(p_out.dtype)
            red = torch.stack([d34[:, 4], d34[:, 13], d34[:, 22]], dim=1)
            # jit.trace を通すので、索引代入ではなく cat で作る
            pad = torch.zeros(p_out.shape[0], p_out.shape[1] - 37,
                              device=p_out.device, dtype=p_out.dtype)
            p_out = p_out - lam * torch.cat([d34, red, pad], dim=1)
        if self.has_bias:
            p_out = p_out + self.action_bias.to(p_out.dtype)
        return p_out, v_head


# ==========================================
# 4. 独立SL凍結評価モジュール (Independent SL Eval)
# ==========================================
_ORACLE_HONOR = {"1z": "E", "2z": "S", "3z": "W", "4z": "N",
                 "5z": "P", "6z": "F", "7z": "C"}
_ORACLE_RED = {"0m": "5mr", "0p": "5pr", "0s": "5sr"}


def _tile_to_mjai(tile):
    '''Table の牌 (天鳳表記) を mjai 表記に直す。

    engine は 2z / 0s のように書くが、waits_of_hand が食うのは S / 5sr の側。
    p0 について tiles_from_obs と突き合わせて 73/73 一致を確認済み。
    '''
    s = tile.to_string()
    if isinstance(s, (bytes, bytearray)):
        s = s.decode()
    return _ORACLE_HONOR.get(s) or _ORACLE_RED.get(s) or s


# 【オラクルの劣化 2026-08-30】既定の 1.0 では劣化しない (従来と完全に同じ)。
# ORACLE_DEGRADE_KEEP=0.6 なら、各聴牌者の待ちを 40% の確率で
# 同じ枚数の無関係な牌に差し替える。AUC はおよそ 0.5 + 0.5*keep になる。
_ORACLE_KEEP = float(os.environ.get("ORACLE_DEGRADE_KEEP", "1.0"))
_ORACLE_RNG = None


def _degrade_waits(w, rng):
    """待ちの枚数を保ったまま、無関係な牌に移す。分布の形を壊さないため。"""
    k = int(w.sum())
    out = np.zeros(34, dtype=w.dtype)
    if k > 0:
        out[rng.choice(34, size=min(k, 34), replace=False)] = 1.0
    return out


def _true_danger34(env, shanten_calc):
    '''他家 3 人の手牌から、牌ごとの真の危険度 (34) を作る。

    定義は mjai_parser._oracle_labels と同一:
      危険度 = 待ち牌 x (立直 1.0 / 非立直 0.6) を 3 家ぶん合計。
    danger 頭が学習しているラベルそのものなので、これが「その頭の上界」になる。

    【なぜ get_obs を使わないか】pymahjong の get_obs は手番の家しか許さない
    (ValueError を投げる)。他家の手牌は Table から直に読む。
    '''
    from mjai_parser import waits_of_hand

    d = np.zeros(34, dtype=np.float32)
    players = env.env.t.players
    for rel in (1, 2, 3):
        seat = rel % 4
        hand = [_tile_to_mjai(x) for x in players[seat].hand]
        melds = [list(m) for m in env.seats[seat].melds]
        # 【13 枚前提が崩れる瞬間がある 2026-08-29】
        # 搶槓 (加槓) の応答窓など、槓宣言者が替わり牌を持って一時的に
        # 14 枚になっている局面がある。waits_of_hand は 13 枚相当を前提に
        # 1 枚足して聴牌判定するので 15 枚になり ValueError で落ちる。
        # 実測で 60 半荘 / 64,461 回の呼び出しでは再現しなかったほど稀だが、
        # 稀な例外が worker を殺し、親を result_queue.get() で 4 時間止めた。
        # ここは上界の測定なので、その席を 1 回飛ばす誤差は無視できる。
        n = len(hand) + sum(min(len(m), 3) for m in melds)
        if n != 13:
            continue
        try:
            w = waits_of_hand(shanten_calc, hand, melds)
        except Exception:
            continue
        if w.any():
            if _ORACLE_KEEP < 1.0 and _ORACLE_RNG is not None:
                if _ORACLE_RNG.random() > _ORACLE_KEEP:
                    w = _degrade_waits(w, _ORACLE_RNG)
            d += w * (1.0 if env.seats[seat].is_riichi else 0.6)
    return d


def evaluation_worker(*args, **kwargs):
    """worker 本体を包み、例外を必ず queue に返す。

    【なぜ要るか 2026-08-29】
    本体には例外処理が一切無く、worker が落ちると result_queue に何も入らない。
    親は `result_queue.get()` で **永遠に待つ**。実際に 16 本中 4 本が
    ValueError で落ち、CPU 使用率 0.9% のまま 4 時間気付かなかった。
    黙って止まるより、うるさく落ちるほうが良い。
    """
    result_queue = args[4] if len(args) > 4 else kwargs["result_queue"]
    worker_id = args[0] if args else kwargs["worker_id"]
    try:
        return _evaluation_worker_impl(*args, **kwargs)
    except BaseException as exc:
        import traceback as _tb
        try:
            result_queue.put({
                "worker_id": worker_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": _tb.format_exc(),
                "seeds": [], "ranks": [], "nets": [],
                "win_count": 0, "deal_in_count": 0, "kyoku_count": 0,
            })
        except Exception:
            pass
        raise


def _evaluation_worker_impl(worker_id, rl_sd, sl_sd, num_hanchan, result_queue, eval_sample=False,
                      danger_lambda: float = 0.0, gate: str = "none",
                      seed_base: int | None = None,
                      riichi_bias: float = 0.0, call_bias: float = 0.0,
                      gate_threshold: float = 0.5,
                      oracle_danger_lambda: float = 0.0):
    """1 プロセスぶんの評価。

    【seed について 2026-08-28】
    pymahjong の Table() は既定で乱数を初期化しない。種を渡さない限り
    **毎回まったく同じ牌山**になる。上流の reset は seed 引数を持つが
    `self.t.seed = seed` と書かれていて Table にその属性は無く、
    渡すと AttributeError で落ちる。だから今まで誰も渡しておらず、
    誰も気づかなかった。

    その結果、これまでの「600 半荘」は同じ配牌を 600 回繰り返していた。
    局面の空間をほとんど探索しておらず、独立標本として計算した
    SE = 0.0456 は不確かさを大幅に過小評価していた。

    ここでは半荘ごとに異なる種を与える。種は worker_id と半荘番号から
    決まるので、**同じ seed_base を使えば別のモデルでも同じ牌の列**になり、
    対応のある比較ができる (配牌の運を相殺できる)。
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    env = MultiAgentMahjongEnvWrapper()
    device = torch.device("cpu")
    from mahjong.shanten import Shanten
    _shanten_for_oracle = Shanten()
    # 劣化の乱数は worker_id だけで決める。pid を使うと走るたびに変わって
    # 対応のある比較ができなくなる。
    if _ORACLE_KEEP < 1.0:
        globals()["_ORACLE_RNG"] = np.random.default_rng(970000 + worker_id)

    # 【構成は重みから読む 2026-09-07】親側 (--eval-only) だけ直しても足りない。
    # 対局は spawn した子で走り、子は state_dict だけ受け取って
    # **ここでもう一度モデルを組む**。既定の旗のままだと v4 が strict で落ち、
    # 1 半荘も走らない。親と同じやり方で重みから構成を決める。
    rl_model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18,
                                        **infer_net_config(rl_sd)).to(device)
    sl_model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18,
                                        **infer_net_config(sl_sd)).to(device)
    rl_model.load_state_dict(rl_sd)
    sl_model.load_state_dict(sl_sd)
    rl_model.eval()
    sl_model.eval()

    # 補正は評価対象 (rl 側) だけ。対戦相手の SL 3 席は素のまま。
    rl_wrapper = PolicyInferenceWrapper(rl_model, danger_lambda, gate,
                                       riichi_bias, call_bias, gate_threshold)
    sl_wrapper = PolicyInferenceWrapper(sl_model)

    dummy_s2d = torch.zeros(1, 256, 4, 9, dtype=torch.float32, device=device)
    dummy_c = torch.zeros(1, 16, dtype=torch.float32, device=device)
    dummy_seq = torch.zeros(1, 72, dtype=torch.int64, device=device)

    traced_rl = torch.jit.trace(rl_wrapper, (dummy_s2d, dummy_c, dummy_seq), check_trace=False)
    traced_sl = torch.jit.trace(sl_wrapper, (dummy_s2d, dummy_c, dummy_seq), check_trace=False)

    opp_models = [traced_sl for _ in range(3)]

    ranks, net_points = [], []
    win_count, deal_in_count, kyoku_count = 0, 0, 0

    def _seed_for(idx: int):
        if seed_base is None:
            return None
        # worker をまたいで一意。同じ seed_base なら別モデルでも同じ列になる。
        return int(seed_base) + worker_id * 1_000_000 + idx

    state_dict, mask, current_player = env.reset_hanchan(seed=_seed_for(0))
    completed_hanchan = 0

    while completed_hanchan < num_hanchan:
        s_2d = torch.tensor(state_dict["state_2d"], dtype=torch.float32, device=device).unsqueeze(0)
        c_vec = torch.tensor(state_dict["cond_vec"], dtype=torch.float32, device=device).unsqueeze(0)
        seq_h = torch.tensor(state_dict["seq_hist"], dtype=torch.int64, device=device).unsqueeze(0)
        t_mask = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            if current_player == 0:
                if _SUIT_SYMMETRIZE:
                    # 【第十四段 2026-08-31】花色置換 6 通りで出力を対称化する。
                    # 厳密に等変なモデルは定義により 6 通りに同じ出力を返すので、
                    # これは第二十九章 第 6 項 (等変を構造に入れる) の収益を
                    # **再学習せずに** 先取りして測る手段になる。
                    # val 8 万件の離線実測では打牌 0.7670 -> 0.7698 (McNemar z=4.33)、
                    # 第二十二章の換算で平均順位 -0.039 に相当した。
                    # 換算はあくまで換算なので、ここで対局で直接測る。
                    p_out = suit_symmetry.symmetrized_logits(
                        lambda a, b, c: traced_rl(a, b, c)[0], s_2d, c_vec, seq_h, t_mask)
                else:
                    p_out, _ = traced_rl(s_2d, c_vec, seq_h)
                if oracle_danger_lambda > 0.0:
                    # 【上界の測定】頭の予測ではなく真の危険度で引く。
                    # 赤 5 (34..36) は 5m/5p/5s (4/13/22) の危険度を写す。
                    _d = _true_danger34(env, _shanten_for_oracle)
                    _corr = np.zeros(p_out.shape[1], dtype=np.float32)
                    _corr[:34] = _d
                    _corr[34], _corr[35], _corr[36] = _d[4], _d[13], _d[22]
                    p_out = p_out - oracle_danger_lambda * torch.from_numpy(_corr).unsqueeze(0)
            else:
                p_out, _ = opp_models[current_player - 1](s_2d, c_vec, seq_h)

        masked_logits = p_out + (1.0 - t_mask) * -1e9
        if eval_sample:
            # 【口径の確認用】学習ロールアウトは四席とも「サンプリング」で打つのに、
            # 評価は貪欲 (argmax) で打っている。エントロピーは全走行で 0.75 前後、
            # つまり方策は決して決定的ではないので、貪欲評価は分布の最頻値だけを見ている。
            # PPO の改善が分布の形に出ていた場合、貪欲評価では原理的に見えない。
            # 学習時と同じサンプラを使うことで、その系統的な取りこぼしを確かめる。
            action_val = int(directml_safe_masked_sample(p_out, t_mask)[0].item())
        else:
            action_val = torch.argmax(masked_logits, dim=-1).item()

        next_state_dict, next_mask, _step_reward, done, next_player, info = env.step(action_val)

        if info["p0_win"]:
            win_count += 1
        if info["p0_deal_in"]:
            deal_in_count += 1
        if info["hand_done"]:
            kyoku_count += 1

        if done:
            my_score = env.scores[0]
            # 【修正】同点の扱い。旧式 sum(x > my_score) + 1 は 4 家同点のとき
            # 全員が 1 位になる。和了率が低い時期は流局同点が頻発するため、
            # 平均順位が実際より大幅に良く出てしまい、フェーズ昇格の黄金指標が壊れる。
            # 実際の麻雀と同じく起家に近い席を上位として同点を割る。
            rank = rank_of(env.scores, seat=0) + 1
            ranks.append(rank)
            net_points.append(my_score - 25000)

            completed_hanchan += 1
            next_state_dict, next_mask, next_player = env.reset_hanchan(
                seed=_seed_for(completed_hanchan))

        state_dict, mask, current_player = next_state_dict, next_mask, next_player

    result_queue.put(
        {
            "worker_id": worker_id,
            "seeds": [_seed_for(i) for i in range(len(ranks))],
            "ranks": ranks,
            "nets": net_points,
            "win_count": win_count,
            "deal_in_count": deal_in_count,
            "kyoku_count": kyoku_count,
        }
    )


def parallel_evaluate_against_sl(rl_model, sl_model, total_hanchan=2500, num_eval_workers=10,
                                 eval_sample=False, danger_lambda: float = 0.0,
                                 gate: str = "none", seed_base: int | None = None,
                                 dump_path: str | None = None,
                                 riichi_bias: float = 0.0, call_bias: float = 0.0,
                                 gate_threshold: float = 0.5,
                                 oracle_danger_lambda: float = 0.0):
    print(f"\n[Eval] 並列評価モジュールを起動: 総目標 {total_hanchan} 半荘 ({num_eval_workers} プロセスで分散実行)")

    rl_sd = {k: v.cpu() for k, v in rl_model.state_dict().items()}
    sl_sd = {k: v.cpu() for k, v in sl_model.state_dict().items()}

    hanchan_per_worker = total_hanchan // num_eval_workers
    result_queue = mp.Queue()
    workers = []

    for i in range(num_eval_workers):
        p = mp.Process(target=evaluation_worker,
                       args=(i, rl_sd, sl_sd, hanchan_per_worker, result_queue,
                             eval_sample, danger_lambda, gate, seed_base,
                             riichi_bias, call_bias, gate_threshold,
                             oracle_danger_lambda))
        p.start()
        workers.append(p)

    eval_pbar = tqdm(total=num_eval_workers, desc="Aggregating Parallel Evals", leave=False)

    all_ranks, all_nets = [], []
    rows = []
    total_wins, total_deals, total_kyoku = 0, 0, 0

    for _ in range(num_eval_workers):
        # 【timeout 2026-08-29】worker が put する前に死ぬ経路 (強制終了など) が
        # 残っているので、無限待ちにはしない。3 時間は最長の走行より十分長い。
        res = result_queue.get(timeout=3 * 3600)
        if res.get("error"):
            for _p in workers:
                _p.terminate()
            raise RuntimeError(
                f"worker {res.get('worker_id')} が落ちた: {res['error']}"
                + chr(10) + res.get("traceback", ""))
        all_ranks.extend(res["ranks"])
        all_nets.extend(res["nets"])
        # 【対応のある比較のため】どの牌山だったかを種で記録する。
        # result_queue の到着順は非決定的なので、順位の配列だけでは
        # モデル間で行を突き合わせられない。種を鍵にすれば突き合わせが確定する。
        for sd, rk, nt in zip(res.get("seeds", []), res["ranks"], res["nets"]):
            rows.append((sd, rk, nt))
        total_wins += res["win_count"]
        total_deals += res["deal_in_count"]
        total_kyoku += res["kyoku_count"]
        eval_pbar.update(1)

    eval_pbar.close()

    for p in workers:
        p.join()

    avg_rank = np.mean(all_ranks)
    avg_net = np.mean(all_nets)
    win_rate = total_wins / max(1, total_kyoku)
    deal_in_rate = total_deals / max(1, total_kyoku)

    if dump_path:
        rows.sort(key=lambda r: (r[0] is None, r[0]))
        with open(dump_path, "w", encoding="utf-8", newline="") as fh:
            fh.write("seed,rank,net\n")
            for sd, rk, nt in rows:
                fh.write(f"{sd},{rk},{nt}\n")
        print(f"[Eval] 半荘ごとの結果を {dump_path} に書いた ({len(rows)} 行)")

    return avg_rank, avg_net, win_rate, deal_in_rate


# ==========================================
# 5. マルチプロセス・ワーカー定義 (Worker Process)
# ==========================================
def sync_params(src_model, dst_model):
    for src_p, dst_p in zip(src_model.parameters(), dst_model.parameters()):
        dst_p.data.copy_(src_p.data)


def _dispatch_batch(reqs, model, b_s2d, b_cvec, b_seqh, b_mask, device, parent_pipes):
    """1 グループぶんを前向きし、結果を各 Worker の Pipe に返す。

    対戦相手プールのために、hero (p0) と対戦相手で別モデルを走らせられるよう
    バッチ処理を関数に切り出した。value / log_prob は p0 の遷移しか保存しないので
    対戦相手側の値は使われないが、Pipe の形式を揃えるため同じキーで返す。
    """
    with torch.no_grad():
        p_out, v_score, _, _, _ = model(b_s2d, b_cvec, b_seqh, rl_mode=True)
        # 【重大な修正】torch.distributions.Categorical は DirectML 上で
        # マスクした非合法アクションを返すことがある (log_prob が
        # log(float32 eps) = -15.94 に張り付く)。その結果ロールアウトの
        # 行動は方策からのサンプルではなくなり、PPO の重要度比は
        # 第0エポックからクリップ上限に飽和していた。
        actions, log_probs = directml_safe_masked_sample(p_out, b_mask)

    actions_np = actions.cpu().numpy()
    v_score_np = v_score.squeeze(-1).cpu().numpy()
    log_probs_np = log_probs.cpu().numpy()

    for idx, r in enumerate(reqs):
        parent_pipes[r["worker_id"]].send({
            "action": int(actions_np[idx]),
            "value": float(v_score_np[idx]),
            "log_prob": float(log_probs_np[idx]),
        })


def async_environment_worker(
    worker_id, request_queue, response_pipe, trajectory_queue, steps_to_collect, shared_phase,
    reward_config=None,
):
    env = MultiAgentMahjongEnvWrapper()
    reward_config = reward_config or RewardConfig()
    decomposition = RewardDecomposition()
    grp = GRPEvaluator(GRP_WEIGHTS_PATH) if reward_config.mode == "grp" else None

    state_dict, mask, current_player = env.reset()
    pending_transition = None
    accumulated_reward = 0.0

    # ローカルメトリクスの初期化
    local_metrics = {"hand_count": 0, "win_count": 0, "deal_in_count": 0, "shanten_reduction": 0}

    while True:
        request_queue.put({
            "worker_id": worker_id,
            # 【修正】以前は astype(np.int8) で量子化していたが、state_2d の
            # チャネル 211/212 (風) と 216-219 (点差) は |値| < 1 の小数のため
            # 全て 0 に潰れていた。サンプリング時と更新時で状態が食い違い、
            # PPO の重要度比が第0エポックから壊れる原因になっていたので float16 に変更。
            # (36KB -> 18KB。値域は [-1, 4] 程度なので float16 の精度で十分)
            "state_2d": state_dict["state_2d"].astype(np.float16),
            "cond_vec": state_dict["cond_vec"].astype(np.float16),
            "seq_hist": state_dict["seq_hist"].astype(np.int16),
            "mask": mask.astype(np.int8),
            # 【対戦相手プール】どのモデルで打たせるかを中央推論に伝える。
            # p0 (学習対象) 以外の 3 席を凍結 SL に任せられるようにする。
            "hero": current_player == 0,
        })

        response = response_pipe.recv()
        action_val = response["action"]

        if current_player == 0:
            log_prob_val = response["log_prob"]
            value_val = response["value"]

            # [修正] アクション実行「前」に、前回の打牌以降に発生した向聴進速を抽出し、
            # 前回の pending_transition に還元する (Credit Assignment Fix)
            current_phase = shared_phase.value
            shaping_reward = decomposition.add(
                "shanten", env._pending_shanten_reduction * reward_config.shanten_scale(current_phase)
            )

            if pending_transition is not None:
                accumulated_reward += shaping_reward
                local_metrics["shanten_reduction"] += env._pending_shanten_reduction

                pending_transition["reward"] = accumulated_reward
                pending_transition["done"] = False
                # 【修正】GAE のブートストラップ用に、この遷移の「次状態」の価値を厳密に添付する。
                # 以前は軌跡末端で values[-1] (= V(s_t) 自身) を V(s_{t+1}) として流用していた。
                # ここでの value_val はまさに次の p0 決定局面 = s_{t+1} の価値なので厳密。
                pending_transition["next_value"] = value_val
                trajectory_queue.put(pending_transition)

            accumulated_reward = 0.0
            env._pending_shanten_reduction = 0

            # [修正] 受入れ (Ukeire) シェーピング。旧実装は phase ゲートが無く、
            # 「純粋 RL」であるはずの Phase 3 でも効き続けていた。
            ukeire_scale = reward_config.ukeire_scale(current_phase)
            if ukeire_scale and action_val < 34:
                obs_93 = env.env.get_obs(0)
                tiles34 = obs_93[0:4].sum(axis=0).astype(np.int32)
                count = ukeire_count(env.shanten_calc, tiles34, action_val)
                accumulated_reward += decomposition.add("ukeire", count * ukeire_scale)

            pending_transition = {
                "worker_id": worker_id,
                "state_2d": state_dict["state_2d"],
                "cond_vec": state_dict["cond_vec"],
                "seq_hist": state_dict["seq_hist"],
                "action": action_val,
                "mask": mask,
                "log_prob": log_prob_val,
                "value": value_val,
            }

        next_state_dict, next_mask, _env_reward, done, next_player, info = env.step(action_val)

        # 【変更】報酬の計算は環境から reward.py へ移した。
        # 環境は「何が起きたか」だけを返し、それをどう評価するかはここで一元管理する。
        step_reward = 0.0
        if reward_config.mode == "grp":
            # 期待順位点の変化。全局で telescope するので局収支と順位ボーナスは足さない
            # (足すと同じものを二重に数えることになる)。
            if info["hand_done"]:
                step_reward += decomposition.add(
                    "grp", grp_hand_reward(grp, reward_config, info, seat=0)
                )
        else:
            if info["hand_done"]:
                step_reward += decomposition.add(
                    "payoff", info["hand_payoff_p0"] * reward_config.hand_payoff_scale
                )
            if done and "final_scores" in info:
                bonus, _rank = hanchan_rank_bonus(reward_config, info["final_scores"])
                step_reward += decomposition.add("rank", bonus)

        if info["p0_win"]:
            local_metrics["win_count"] += 1
        if info["p0_deal_in"]:
            local_metrics["deal_in_count"] += 1
        if info["hand_done"]:
            local_metrics["hand_count"] += 1

        if pending_transition is not None:
            accumulated_reward += float(step_reward)

        if done:
            if pending_transition is not None:
                pending_transition["reward"] = accumulated_reward
                pending_transition["done"] = True
                pending_transition["next_value"] = 0.0  # 終端状態の価値は 0
                pending_transition["metrics"] = local_metrics.copy()  # 半荘完了時にメトリクスを送信
                pending_transition["reward_parts"] = decomposition.snapshot()
                trajectory_queue.put(pending_transition)

            accumulated_reward = 0.0
            pending_transition = None
            local_metrics = {"hand_count": 0, "win_count": 0, "deal_in_count": 0, "shanten_reduction": 0}
            decomposition.reset()
            next_state_dict, next_mask, next_player = env.reset()

        state_dict, mask, current_player = next_state_dict, next_mask, next_player


# ==========================================
# 6. PPO エンジン (動的学習率 & 分離バッファ対応)
# ==========================================
class HeroReplayBuffer:
    def __init__(self, max_size=10000):
        self.buffer = deque(maxlen=max_size)

    def add(self, s_2d, c_vec, seq_h, action, mask):
        self.buffer.append((s_2d, c_vec, seq_h, action, mask))

    def sample(self, batch_size):
        if len(self.buffer) == 0:
            return None
        batch_size = min(batch_size, len(self.buffer))
        batch = random.sample(self.buffer, batch_size)

        s_2d = [item[0] for item in batch]
        c_vec = [item[1] for item in batch]
        seq_h = [item[2] for item in batch]
        actions = [item[3] for item in batch]
        masks = [item[4] for item in batch]

        return s_2d, c_vec, seq_h, actions, masks


class PPOBuffer:
    def __init__(self, num_workers):
        self.num_workers = num_workers
        self.clear()

    def clear(self):
        self.trajectories = {
            i: {
                "states_2d": [],
                "cond_vecs": [],
                "seq_hists": [],
                "actions": [],
                "masks": [],
                "log_probs": [],
                "rewards": [],
                "state_values": [],
                "next_values": [],
                "dones": [],
            }
            for i in range(self.num_workers)
        }

    def add(self, worker_id, step_data):
        traj = self.trajectories[worker_id]
        traj["states_2d"].append(step_data["state_2d"])
        traj["cond_vecs"].append(step_data["cond_vec"])
        traj["seq_hists"].append(step_data["seq_hist"])
        traj["actions"].append(step_data["action"])
        traj["masks"].append(step_data["mask"])
        traj["log_probs"].append(step_data["log_prob"])
        traj["rewards"].append(step_data["reward"])
        traj["state_values"].append(step_data["value"])
        traj["next_values"].append(step_data["next_value"])
        traj["dones"].append(step_data["done"])


class PPOKLPenaltyTrainer:
    def __init__(self, model, sl_model, device, num_workers, lr=1.5e-4, kl_beta=0.01,
                 ppo_epochs=4, sil_coef=0.1, entropy_coef=0.01,
                 gamma=1.0, gae_lambda=0.95, adv_norm="batch"):
        self.device = device
        self.model = model.to(self.device)
        self.sl_model = sl_model.to(self.device)
        self.sl_model.eval()
        self.optimizer = DirectMLSafeAdamW(self.model.parameters(), lr=lr, weight_decay=1e-3)
        self.kl_beta = kl_beta
        self.clip_eps = 0.2
        self.ppo_epochs = ppo_epochs
        # SIL (自己模倣) と entropy ボーナスの係数。
        # 【実測】既定 (sil=0.1, entropy=0.01, kl_beta=0.01) では、損失への寄与が
        #   SIL +0.063 / KL +0.0035 と、模倣項が錨の 18 倍になる。
        # しかも hero への収録条件が「絶対 return > 0.1」で、価値のベースラインと
        # 比べていないため、学習初期は **運が良かっただけの手** を強く模倣する。
        # 実測では 20 反復で鳳凰卓との打牌一致率が 0.747 -> 0.525、
        # 立直率が人間の 1.9 倍まで暴走した。
        self.sil_coef = sil_coef
        self.entropy_coef = entropy_coef
        # 【修正】0.99 では p0 の 1 半荘 150+ ステップに対して 0.99^150 ≈ 0.22 まで減衰し、
        # 順位ボーナスが序盤にほとんど伝わらなかった。終局の順位が目的関数なので 1.0 に近づける。
        #
        # 【ただし 1.0 には代償がある】gamma=1.0 は GRP 報酬が
        # 「終局順位点 - 開始局面 EV」に telescope する前提そのものだが、
        # 同時に 1 半荘ぶんの牌運をすべて 1 手の advantage に載せてしまう。
        # 実測: explained_var の上限は約 0.3、価値頭だけ訓練すると過学習して逆に下がる
        # (+0.272 -> +0.099)。回報がほぼ予測不能ということは advantage の大半が牌運で、
        # 方策勾配は雑音になる。gamma を下げるのは信用割当の射程を縮めて
        # 分散を減らす操作 —— ただし目的関数が「最終順位の最大化」から
        # ずれる (バイアスと分散の交換) ので、既定は 1.0 のまま変えない。
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.buffer = PPOBuffer(num_workers)
        self.hero_buffer = HeroReplayBuffer(max_size=10000)

        # KL 錨定を「SL 事前分布が信頼できる次元」だけに限定するマスク。
        #
        # 【経緯】もともとは 48..53 (宣言系) を無条件で除外していた。旧データセットに
        # reach / hora / pass サンプルが無く、その次元の SL 事前分布がゼロ同然だったため、
        # KL がそこへ策略を引き戻して和了アクションを永久に殺していたからである。
        #
        # 【現在】データセットは修正済みで、宣言系の出力行も学習されている
        # (gate_sl の死行チェックを通過する)。健全な次元まで除外し続けると、
        # **最も崩れやすい宣言系に錨が無い** という逆の危険が生じる。
        # そこで固定リストをやめ、凍結ベースラインの重みから毎回判定する。
        # 判定基準は gate_sl と同じ「打牌行ノルム中央値の 50% 以上なら学習済み」。
        self.kl_trust_mask = self._build_kl_trust_mask()

        # 診断用: 直近の更新における第0エポックの重要度比 (1.0 から離れていたら
        # サンプリング側と更新側で状態/モードが食い違っている)
        # 【修正】これらの初期化は元々 _build_kl_trust_mask の return の後ろに
        # 置かれており、一度も実行されない死コードだった。update_from_buffer が
        # 同名の属性を代入するため今まで表面化しなかったが、初回更新より前に
        # 読むと AttributeError になる (value_only がまさにそれで落ちた)。
        self.last_first_epoch_ratio = float("nan")
        self.last_loss_parts: dict[str, float] = {}
        # 【価値ウォームアップ】True の間は方策を一切動かさず、価値頭と補助頭だけ学習する。
        # SL の value 頭は「0.5*局収支 + 0.5*順位点」という別目標の絶対量で学んでおり、
        # PPO の GRP 回報 (中心化された相対量) を最初は説明できない。
        # 実測: explained_var は自己対局で 0.092、対戦相手プールでは 0.050 まで落ちる。
        # V が回報を説明できないと advantage は回報そのもの (= 大半が牌運) の雑音になり、
        # 方策勾配は良い初期化から雑音でランダムウォークするだけになる。
        self.value_only = False
        # advantage の正規化方式。既定 batch は毎回このバッチの std で割るため、
        # 信号がどれだけ弱くても更新幅が一定になる。running は反復間 EMA を使う。
        self.adv_norm = adv_norm
        self.adv_std_ema: float | None = None
        self.last_adv_scale = float("nan")

    def _build_kl_trust_mask(self, min_ratio: float = 0.5):
        mask = torch.ones(A.N_ACTIONS, device=self.device)
        with torch.no_grad():
            norms = self.sl_model.policy_out.weight.detach().float().cpu().norm(dim=1)
        reference = float(norms[:34].median())
        dead = []
        for i in A.DECLARATION_ACTIONS:
            if reference <= 0 or float(norms[i]) < reference * min_ratio:
                mask[i] = 0.0
                dead.append(A.ACTION_NAMES[i])
        if dead:
            print(f" -> [KL] SL 事前分布が死んでいる次元を錨定から除外しました: {dead}")
            print("    (本来は SL をやり直すべき状態です。gate_sl を確認してください)")
        else:
            print(" -> [KL] 宣言系を含む全 54 次元で SL 事前分布を錨定に使います")
        return mask

    def set_learning_rate(self, new_lr):
        for g in self.optimizer.param_groups:
            g["lr"] = new_lr

    def update_from_buffer(self, current_phase, mini_batch_size=256):
        all_s_2d, all_c_vec, all_seq_h = [], [], []
        all_actions, all_masks, all_old_log_probs = [], [], []
        all_advantages, all_returns, all_old_values = [], [], []
        # 計器用: V に依存しない、実際の割引後回報 (reward-to-go)
        all_true_returns: list[float] = []

        total_steps = 0

        for traj in self.buffer.trajectories.values():
            rewards = traj["rewards"]
            if len(rewards) == 0:
                continue

            values = traj["state_values"]
            next_values = traj["next_values"]
            dones = traj["dones"]
            T = len(rewards)
            total_steps += T

            # 【修正】各遷移が自前で厳密な V(s_{t+1}) を持つ (worker 側で添付)。
            # 以前は軌跡末端で V(s_t) を V(s_{t+1}) として流用していた。
            w_advantages = np.zeros(T, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(T)):
                delta = rewards[t] + self.gamma * next_values[t] * (1 - dones[t]) - values[t]
                gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
                w_advantages[t] = gae

            all_advantages.extend(w_advantages)
            all_returns.extend(w_advantages + np.array(values))
            # 実際の reward-to-go。done で切って、V を一切使わずに積む。
            _rtg = np.zeros(T, dtype=np.float64)
            _acc = 0.0
            for t in range(T - 1, -1, -1):
                if dones[t]:
                    _acc = 0.0
                _acc = rewards[t] + self.gamma * _acc
                _rtg[t] = _acc
            all_true_returns.extend(_rtg)

            all_s_2d.extend(traj["states_2d"])
            all_c_vec.extend(traj["cond_vecs"])
            all_seq_h.extend(traj["seq_hists"])
            all_actions.extend(traj["actions"])
            all_masks.extend(traj["masks"])
            all_old_log_probs.extend(traj["log_probs"])
            all_old_values.extend(values)

        if total_steps == 0:
            return 0.0, 0.0

        # 【新增】将高质量操作存入 Hero Buffer (SIL)
        # 仅在 Phase 1/2 生效。避免在 Phase 3 陷入局部最优（见逃等高级战术需要自由探索）。
        if current_phase < 3:
            for i in range(len(all_returns)):
                if all_returns[i] > 0.1:
                    self.hero_buffer.add(
                        all_s_2d[i], all_c_vec[i], all_seq_h[i], all_actions[i], all_masks[i]
                    )

        # 【修正】更新も eval モードで行う。
        # このネットワークは 18 個の Dropout2d(p=0.30) を持つため、更新時だけ train() にすると
        # サンプリング時の方策と更新時の方策が別物になり、PPO の重要度比が
        # 第0エポックから 1.0 にならない (実測 ratio ≈ 100)。
        # eval() は Dropout と BatchNorm の挙動を変えるだけで勾配は普通に流れる。
        # BatchNorm の移動統計も SL 由来のものを保ち、自己対局のミニバッチで汚さない。
        self.model.eval()

        s_2d = torch.tensor(np.array(all_s_2d), dtype=torch.float32, device=self.device)
        c_vec = torch.tensor(np.array(all_c_vec), dtype=torch.float32, device=self.device)
        seq_h = torch.tensor(np.array(all_seq_h), dtype=torch.int64, device=self.device)
        actions = torch.tensor(all_actions, dtype=torch.int64, device=self.device)
        masks = torch.tensor(np.array(all_masks), dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(all_old_log_probs, dtype=torch.float32, device=self.device)

        advantages = torch.tensor(all_advantages, dtype=torch.float32, device=self.device)
        returns = torch.tensor(all_returns, dtype=torch.float32, device=self.device)
        old_values_tensor = torch.tensor(all_old_values, dtype=torch.float32, device=self.device)

        # 【計器】explained variance = 1 - Var(returns - V) / Var(returns)。
        # 価値関数が回帰目標をどれだけ説明できているかの標準診断。
        # 1.0 に近ければ advantage はほぼ純粋な行動由来、0 付近なら V は役に立っておらず
        # advantage は回報そのもの (= 麻雀では大半が牌運) のノイズになる。負なら平均より悪い。
        # SL の value 頭は「0.5*局収支 + 0.5*順位点」という別目標で学んだ絶対量なので、
        # GRP の中心化された回報に対して初期値がどれだけズレているかをここで実測する。
        # 【重大な修正】以前はここで returns を回帰目標に使っていたが、
        # returns = advantages + values (768 行目) なので
        #   1 - Var(returns - V)/Var(returns) = 1 - Var(GAE)/Var(GAE + V)
        # となり、「V が真の回報をどれだけ説明できるか」を全く測っていなかった。
        # 自己言及的な量なので実際より遥かに良く見え、+0.3〜+0.4 と出ていた。
        #
        # オフライン検証 (_oracle_probe.py, 11,984 サンプル):
        #   実際の回報に対する SL value_head の explained_var は **-1.53**。
        #   value_head が読む hidden(1024) から回帰しても **+0.013** しか説明できず、
        #   オラクル観測 (他家の手牌 612 次元) を足しても **+0.016**。
        #   つまり逐局 GRP 回報は情報を足しても本質的に予測不能。
        #
        # ここでは V(s) を、その遷移が属する軌跡の**実際の割引後回報**と突き合わせる。
        _ret_np = np.asarray(all_true_returns, dtype=np.float64)
        _val_np = np.asarray(all_old_values, dtype=np.float64)
        _ret_var = float(_ret_np.var())
        self.last_explained_var = (
            1.0 - float((_ret_np - _val_np).var()) / _ret_var if _ret_var > 1e-12 else float("nan"))
        self.last_return_std = float(np.sqrt(_ret_var))
        self.last_value_mean = float(_val_np.mean())
        self.last_return_mean = float(_ret_np.mean())

        # 【advantage の正規化】既定 (batch) は毎回このバッチの標準偏差で割る。
        # つまり真の信号がどれだけ弱くても更新幅は常に一定になる ——
        # 「kl がどこまで離れたかで順位が決まる」という実測 (5 点で単調) と整合する挙動。
        #
        # running: 標準偏差を反復間の指数移動平均にする。尺度は平均的に 1 のままなので
        #   学習率と交絡しないが、信号の弱いバッチはそのぶん更新が小さくなる。
        #   これが検証したい仮説そのもの。
        # center: 平均を引くだけ。ベースラインとしての性質は保つが尺度が ~0.3 に落ちるため
        #   実効学習率が 3 倍下がるのと同義になり、単変数にならない (比較用に残す)。
        adv_mean = advantages.mean()
        adv_std = torch.sqrt(torch.mean((advantages - adv_mean) ** 2) + 1e-8)
        if self.adv_norm == "running":
            cur = float(adv_std)
            if self.adv_std_ema is None:
                self.adv_std_ema = cur
            else:
                self.adv_std_ema = 0.9 * self.adv_std_ema + 0.1 * cur
            advantages = (advantages - adv_mean) / (self.adv_std_ema + 1e-8)
        elif self.adv_norm == "center":
            advantages = advantages - adv_mean
        else:
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)
        self.last_adv_scale = float(torch.sqrt(torch.mean(advantages ** 2)))

        classes = torch.arange(54, device=self.device).unsqueeze(0)
        one_hot_actions = (actions.unsqueeze(1) == classes).to(torch.float32)

        total_parts = dict.fromkeys(("policy", "value", "kl", "sil", "aux"), 0.0)
        total_ppo_loss = 0.0
        total_entropy_val = 0.0
        batch_size = total_steps
        indices = np.arange(batch_size)
        num_updates = 0

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start_idx in range(0, batch_size, mini_batch_size):
                end_idx = start_idx + mini_batch_size
                mb_indices = indices[start_idx:end_idx]

                mb_s_2d = s_2d[mb_indices]
                mb_c_vec = c_vec[mb_indices]
                mb_seq_h = seq_h[mb_indices]
                mb_one_hot_actions = one_hot_actions[mb_indices]
                mb_masks = masks[mb_indices]
                mb_old_log_probs = old_log_probs[mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]
                mb_old_values = old_values_tensor[mb_indices]

                p_out, v_score, aux_t, aux_d, aux_w = self.model(mb_s_2d, mb_c_vec, mb_seq_h, rl_mode=True)
                new_values = v_score.squeeze(-1)
                log_probs_all, p_out_masked = masked_log_probs(p_out, mb_masks)
                new_probs = F.softmax(p_out_masked, dim=-1)

                with torch.no_grad():
                    sl_out, _, sl_t, sl_d, sl_w = self.sl_model(mb_s_2d, mb_c_vec, mb_seq_h, rl_mode=False)

                    if mb_masks.size(-1) == 34:
                        full_mask = torch.zeros(mb_masks.size(0), 54, device=self.device)
                        full_mask[:, :34] = mb_masks
                        full_mask[:, 34:] = 1.0
                    else:
                        full_mask = mb_masks

                    sl_probs = F.softmax(sl_out + (1.0 - full_mask) * -1e9, dim=-1)
                    sl_t_target = torch.sigmoid(sl_t)
                    sl_d_target = torch.sigmoid(sl_d)
                    sl_w_target = torch.sigmoid(sl_w)

                new_log_probs = (log_probs_all * mb_one_hot_actions).sum(dim=-1)
                entropy = -(new_probs * log_probs_all).sum(dim=-1).mean()

                log_diff = torch.clamp(new_log_probs - mb_old_log_probs, -5.0, 5.0)
                ratios = torch.exp(log_diff)
                if num_updates == 0:
                    # 第0エポック・第0ミニバッチでは方策が未更新なので比は 1.0 のはず。
                    # ここが 1 から離れる = サンプリングと更新で状態表現か train/eval モードが違う。
                    self.last_first_epoch_ratio = float(ratios.mean().item())
                ratios_bounded = torch.clamp(ratios, 0.0, 3.0)

                surr1 = ratios_bounded * mb_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                v_clipped = mb_old_values + torch.clamp(new_values - mb_old_values, -self.clip_eps, self.clip_eps)
                # 【重大】F.smooth_l1_loss は DirectML では使えない。この損失を
                # 和に加えるだけで方策側の勾配まで 1/6600 に潰れる (SL で実測)。
                # models.directml_safe_huber の docstring を参照。
                vf_loss1 = directml_safe_huber(new_values, mb_returns, 1.0, reduction="none")
                vf_loss2 = directml_safe_huber(v_clipped, mb_returns, 1.0, reduction="none")
                value_loss = torch.max(vf_loss1, vf_loss2).mean()

                # 信頼できる次元のみに条件付けた KL (死行があればその次元だけ除外される)
                trust = self.kl_trust_mask.unsqueeze(0) * mb_masks
                sl_p_trusted = sl_probs * trust
                new_p_trusted = new_probs * trust
                sl_p_trusted = sl_p_trusted / sl_p_trusted.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                new_p_trusted = new_p_trusted / new_p_trusted.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                kl_div = (
                    sl_p_trusted
                    * (
                        torch.log(torch.clamp(sl_p_trusted, min=1e-8))
                        - torch.log(torch.clamp(new_p_trusted, min=1e-8))
                    )
                ).sum(dim=-1).mean()

                loss_aux_t = directml_safe_bce_with_logits(aux_t, sl_t_target)
                loss_aux_d = directml_safe_bce_with_logits(aux_d, sl_d_target)
                loss_aux_w = directml_safe_bce_with_logits(aux_w, sl_w_target)
                aux_loss = 0.05 * (loss_aux_t + loss_aux_d + loss_aux_w)

                # 【新增】计算自我模仿学习损失 (SIL Loss)
                sil_loss_val = 0.0
                if current_phase < 3:
                    hero_batch = self.hero_buffer.sample(128)
                    if hero_batch is not None:
                        h_s2d, h_cvec, h_seqh, h_actions, h_masks = hero_batch
                        h_s2d_t = torch.tensor(np.array(h_s2d), dtype=torch.float32, device=self.device)
                        h_cvec_t = torch.tensor(np.array(h_cvec), dtype=torch.float32, device=self.device)
                        h_seqh_t = torch.tensor(np.array(h_seqh), dtype=torch.int64, device=self.device)
                        h_acts_t = torch.tensor(h_actions, dtype=torch.int64, device=self.device)
                        h_masks_t = torch.tensor(np.array(h_masks), dtype=torch.float32, device=self.device)

                        h_p_out, _, _, _, _ = self.model(h_s2d_t, h_cvec_t, h_seqh_t, rl_mode=True)
                        h_masked_logits = h_p_out + (1.0 - h_masks_t) * -1e9
                        sil_loss_val = F.cross_entropy(h_masked_logits, h_acts_t)

                if self.value_only:
                    # 方策を「動かす」項 (policy / entropy / sil) を外す。
                    # 【重要】KL 錨だけは残す。価値頭と方策頭は主幹を共有しているので、
                    # 損失項を外しただけでは方策は凍結されない —— 価値損失の勾配が
                    # 主幹を書き換え、方策出力もろとも動いてしまう。
                    # 実測 (KL も外した初版): 熵 0.917 -> 0.968、kl 0.155 -> 0.251 と
                    # 錨のある走行より速く暴れた。ウォームアップのつもりが
                    # 「無拘束の主幹ドリフト」になっていた。
                    total_loss = 1.0 * value_loss + aux_loss + self.kl_beta * kl_div
                else:
                    total_loss = (policy_loss + 1.0 * value_loss
                                  - self.entropy_coef * entropy
                                  + self.kl_beta * kl_div + aux_loss
                                  + self.sil_coef * sil_loss_val)

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                total_ppo_loss += total_loss.item()
                total_entropy_val += entropy.item()
                # 【必須の計器】総和しか見ていないと、どの項が学習を動かしているか分からない。
                # SL では「損失値は正しいのに勾配が壊れている」不具合を、分項が無いせいで
                # 数日見逃した。同じ轍を踏まないよう、PPO でも内訳を必ず残す。
                total_parts["policy"] += float(policy_loss)
                total_parts["value"] += float(value_loss)
                total_parts["kl"] += float(kl_div)
                total_parts["sil"] += float(sil_loss_val)
                total_parts["aux"] += float(aux_loss)
                num_updates += 1

        self.buffer.clear()
        if num_updates > 0:
            self.last_loss_parts = {k: v / num_updates for k, v in total_parts.items()}
        # 【修正】サンプリング (中央バッチ推論) は必ず eval モードで行う。
        # 以前は train() のままだったため 18 個の Dropout2d(p=0.30) が有効になり、
        # BatchNorm も 1~30 サンプルのミニバッチ統計を使っていた。
        self.model.eval()
        if num_updates > 0:
            return total_ppo_loss / num_updates, total_entropy_val / num_updates
        return 0.0, 0.0


# ==========================================
# 7. メイン実行スクリプト (動的フェーズ統合 & 安全保存対応版)
# ==========================================
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    print("=" * 60)
    print("🚀 PPO マルチエージェント自己対局 (動的フェーズ統合 & 安全なチェックポイント保存)")
    print("=" * 60)

    # --- ハイパーパラメータ -------------------------------------------------
    # 【重要】これらは PPO の value loss が壊れていた (F.smooth_l1_loss の DirectML 不具合)
    # 時期に観察して決めた値なので、そのまま信用してはいけない。
    # 少ない worker / 短い評価で挙動を確かめられるよう、CLI から上書きできる。
    ap = argparse.ArgumentParser(description="PPO マルチエージェント自己対局")
    ap.add_argument("--num-workers", type=int, default=30)
    ap.add_argument("--steps-per-worker", type=int, default=256)
    ap.add_argument("--eval-interval", type=int, default=500, help="何イテレーションごとに評価するか")
    ap.add_argument("--eval-hanchan", type=int, default=2500, help="1 回の評価で回す半荘数")
    ap.add_argument("--lr", type=float, default=None,
                    help="指定するとフェーズ既定の学習率を上書きする (既定 1.5e-4/3e-5/1e-5)")
    ap.add_argument("--kl-beta", type=float, default=None,
                    help="指定するとフェーズ既定の KL 係数を上書きする (既定 0.01/0.03/0.05)")
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--sil-coef", type=float, default=0.1,
                    help="自己模倣 (SIL) の係数。0 で無効。既定は KL 錨の 18 倍の強さになる")
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--max-iterations", type=int, default=None,
                    help="このイテレーション数で打ち切る (スモークテスト用)")
    ap.add_argument("--rank-target", type=float, default=2.40)
    # 補助シェーピングの強さを実験ごとに変えられるようにする (既定 1.0 = reward.py の値)。
    # 自己対局では 4 席とも同じ方策なので GRP 報酬の期待値は構造的に 0 になる。
    # 一方 shanten/ukeire は「鳴けば必ず貰える」ほぼ決定的な信号なので、
    # 実効的な勾配がシェーピングに乗っ取られていないかを 0 にして確かめる必要がある。
    # 【対戦相手プール】自己対局では四席とも同一方策なので平均順位は構造的に 2.50 で
    # 固定され、「強くなった」という信号が内部に存在しない。sl にすると p0 以外の
    # 3 席を凍結 SL に任せ、評価と同じ土俵で勾配が立つようにする。
    # 【GAE】gamma=1.0 は GRP 報酬が「終局順位点 - 開始局面 EV」に telescope する前提だが、
    # 同時に 1 半荘ぶんの牌運を 1 手の advantage に載せる。実測 explained_var の上限は約 0.3。
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="割引率。1.0 未満は信用割当の射程を縮めて分散を下げるが目的関数がずれる")
    ap.add_argument("--gae-lambda", type=float, default=0.95,
                    help="GAE の lambda。下げると V に頼る分バイアスが増える")
    ap.add_argument("--reset-value-head", action="store_true",
                    help="開始時に value_head をゼロ初期化する。SL の value 頭は別目標の"
                         "絶対量なので GRP 回報に対して explained_var = -1.53 と実測された")
    ap.add_argument("--adv-norm", choices=["batch", "running", "center"], default="batch",
                    help="advantage 正規化。batch=毎回のstdで割る(従来), "
                         "running=反復間EMAのstdで割る, center=平均を引くだけ")
    ap.add_argument("--value-warmup", type=int, default=0,
                    help="最初の N イテレーションは価値頭と補助頭だけを学習し、方策を凍結する")
    ap.add_argument("--opponent", choices=["self", "sl"], default="self",
                    help="ロールアウト時の p0 以外の席。self=現方策 (従来), sl=凍結SLベースライン")
    ap.add_argument("--shanten-scale", type=float, default=1.0,
                    help="向聴シェーピングの倍率。0 で無効")
    ap.add_argument("--ukeire-scale", type=float, default=1.0,
                    help="受入れシェーピングの倍率。0 で無効")
    ap.add_argument("--eval-only", metavar="CKPT", default=None,
                    help="このチェックポイントを SL ベースラインと対局させ、平均順位を出して終了する。"
                         " 500 反復待たずに強さを測るため")
    ap.add_argument("--eval-only-hanchan", type=int, default=600)
    ap.add_argument("--oracle-danger-lambda", type=float, default=0.0,
                    help="danger 頭の予測ではなく **真の危険度** で logit を引く。"
                         "この 1 信号の上界を測るためのもので、打ち手としては反則。"
                         "真値は 1 家あたり 0.6/1.0 なので予測側とは量綱が約 1000 倍違う。"
                         "効かせたい範囲は 0.2 〜 3。")
    ap.add_argument("--gate-threshold", type=float, default=0.5,
                    help="--gate turn_hard のとき、補正が効き始める進行度。"
                         "進行度 = 1 - tiles_left/70 で、局の初めが 0、流局が 1。")
    ap.add_argument("--riichi-bias", type=float, default=0.0,
                    help="立直宣言 (action 48) の logit に足す定数。"
                         "正なら立直しやすく、負ならしにくくなる。")
    ap.add_argument("--call-bias", type=float, default=0.0,
                    help="鳴き (chi/pon/kan) の logit に足す定数。"
                         "正なら鳴きやすく、負ならしにくくなる。")
    ap.add_argument("--eval-dump", metavar="CSV", default=None,
                    help="半荘ごとの (種, 順位, 収支) を CSV に落とす。"
                         "同じ --eval-seed の別モデルと種で突き合わせれば対応のある検定ができる。")
    ap.add_argument("--danger-lambda", type=float, default=0.0,
                    help="評価対象の打牌 logit を danger 予測で引く強さ。"
                         "0 なら素の方策。机上では 20 で 2.3%%、50 で 4.8%%、"
                         "100 で 7.8%% の手が変わる")
    ap.add_argument("--eval-seed", type=int, default=20260828,
                    help="半荘ごとの牌山の種。同じ値を使えば別モデルでも同じ牌の列に"
                         "なるので対応のある比較ができる。None にすると従来どおり"
                         "毎回同じ牌山になる (pymahjong の既定) ので推奨しない")
    ap.add_argument("--gate", choices=["none", "tenpai", "value", "turn", "turn_hard"], default="none",
                    help="tenpai: lambda に max_i P(他家 i 聴牌) を掛ける (一方向、締めるだけ)。"
                         "value: lambda に tanh(V(s)) を掛ける (双方向、"
                         "リード時は締め、劣勢時は押す)")
    # 【メモリ】評価は 10 プロセスが同時に起動し、1 つ約 855MB を一気に確保する。
    # 学習側 (主 5.7GB + 30 worker 1.7GB) が常駐したままなので、
    # 32GB 機では空きが 2GB を切り、VSCode の描画プロセスが OOM で落ちた
    # (code 0xE0000008)。並列度は対局内容に影響しないので、下げれば安全に峰値を削れる。
    ap.add_argument("--eval-workers", type=int, default=10,
                    help="評価の並列プロセス数。下げると峰値メモリが減り、評価は線形に遅くなる")
    # 学習ロールアウトはサンプリング、評価は貪欲 —— 同じ方策を別の口径で測っている。
    ap.add_argument("--eval-sample", action="store_true",
                    help="評価も学習と同じサンプリングで打つ (既定は貪欲)")
    cli = ap.parse_args()

    if cli.eval_only:
        # 学習を一切行わない評価専用モード。
        # 「人間との一致率」は PPO の目的関数ではない (PPO は順位 EV を最大化するために
        # わざと人間から離れる)。強くなったかどうかは SL と直接対局させて測るしかない。
        _dev = torch.device("cpu")
        # 【構成は重みから読む 2026-09-06】既定の旗で組むと、第十八段の v4
        # (value_classes=4 + 補助頭 2 つ) が strict の load_state_dict で落ちる。
        # 席 0 と席 1-3 で構成が違ってよい (v4 対 3 x v3 がまさにそれ)。
        _sa = load_policy_state(cli.eval_only)[1]
        _sb = load_policy_state("sl_baseline_frozen.pth")[1]
        _ca, _cb = infer_net_config(_sa), infer_net_config(_sb)
        _a = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **_ca).to(_dev)
        _b = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18, **_cb).to(_dev)
        # strict のまま。読めたこと自体が構成推定の正しさの証拠になる。
        _a.load_state_dict(_sa)
        _b.load_state_dict(_sb)
        _a.eval()
        _b.eval()
        print(f"[Eval-only] {cli.eval_only}  vs  sl_baseline_frozen.pth"
              f"  ({'サンプリング' if cli.eval_sample else '貪欲'}手番)")
        print(f"  席 0 の構成: {_ca}")
        print(f"  席 1-3 の構成: {_cb}")
        _res = parallel_evaluate_against_sl(
            _a, _b, total_hanchan=cli.eval_only_hanchan, num_eval_workers=cli.eval_workers,
            eval_sample=cli.eval_sample, danger_lambda=cli.danger_lambda,
            gate=cli.gate, seed_base=cli.eval_seed, dump_path=cli.eval_dump,
            riichi_bias=cli.riichi_bias, call_bias=cli.call_bias,
            gate_threshold=cli.gate_threshold,
            oracle_danger_lambda=cli.oracle_danger_lambda)
        print(f"[Eval-only] 結果: {_res}")
        print("  平均順位 2.50 が互角。2.50 未満なら PPO 側が強い")
        raise SystemExit(0)

    NUM_WORKERS = cli.num_workers
    STEPS_PER_WORKER = cli.steps_per_worker

    # --- 学習制御のしきい値 (旧: 関数内に直書き) ---------------------------
    # プラトー判定は「直近 N 回の評価順位の回帰直線」で行う。
    PLATEAU_WINDOW = 5
    PLATEAU_SLOPE_MAX = 0.02  # 順位の傾き (1 評価あたりの改善量)
    PLATEAU_RESID_MAX = 0.06  # 回帰残差の標準偏差
    # 昇格の黄金指標。RANK_TARGET を切れば無条件、そうでなければ素点条件つき
    RANK_TARGET = cli.rank_target
    RANK_TARGET_SOFT = RANK_TARGET + 0.05
    NET_TARGET_SOFT = -1200.0
    PHASE2_WIN_RATE_MIN = 0.05  # 流局聴牌罰符だけで昇格するのを防ぐ
    EVAL_INTERVAL = cli.eval_interval
    EVAL_HANCHAN = cli.eval_hanchan
    OPPONENT_MODE = cli.opponent
    EVAL_WORKERS = cli.eval_workers
    VALUE_WARMUP = cli.value_warmup
    if VALUE_WARMUP:
        print(f" -> [Warmup] 最初の {VALUE_WARMUP} イテレーションは価値頭のみ学習します "
              "(方策は凍結。explained_var が上がるのを待つ)")
    if OPPONENT_MODE != "self":
        print(f" -> [Opponent] ロールアウトの p0 以外の席: {OPPONENT_MODE} "
              "(自己対局では平均順位が構造的に 2.50 で固定されるため)")
    print(f" -> [Config] workers={NUM_WORKERS} steps/worker={STEPS_PER_WORKER} "
          f"ppo_epochs={cli.ppo_epochs} eval={EVAL_HANCHAN} 半荘/{EVAL_INTERVAL} iter"
          + (f" max_iter={cli.max_iterations}" if cli.max_iterations else ""))

    reward_config = RewardConfig()
    if cli.shanten_scale != 1.0 or cli.ukeire_scale != 1.0:
        reward_config.shanten_weight = {
            k: v * cli.shanten_scale for k, v in reward_config.shanten_weight.items()}
        reward_config.ukeire_weight = {
            k: v * cli.ukeire_scale for k, v in reward_config.ukeire_weight.items()}
        print(f" -> [Reward] シェーピング倍率を上書き: shanten x{cli.shanten_scale} "
              f"ukeire x{cli.ukeire_scale}")
    if reward_config.mode == "grp" and not os.path.exists(GRP_WEIGHTS_PATH):
        raise SystemExit(
            f"順位予測器 {GRP_WEIGHTS_PATH} が見つかりません。\n"
            "先に `python placement_model.py --max-files 30000` を実行してください (数分)。\n"
            "素点ベースの報酬に戻すなら reward.RewardConfig.mode を \"points\" にしてください。"
        )
    print(f" -> [Reward] 報酬設定: {reward_config.as_dict()}")
    TARGET_BUFFER_SIZE = NUM_WORKERS * STEPS_PER_WORKER

    if torch_directml.is_available():
        device = torch_directml.device()
    else:
        device = torch.device("cpu")

    model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(device)
    sl_base_model = SmartMahjongMultiTaskNet(input_channels=256, num_blocks=18).to(device)

    # SL の凍結ベースライン。KL 錨定と評価の基準であり、上書きしてはならない。
    # supervised_trainer.py が sl_baseline_frozen.pth として書き出す。
    BASE_POLICY_CANDIDATES = ("sl_baseline_frozen.pth", "smart_mahjong_base_policy_v3.pth")
    base_policy_path = next((p for p in BASE_POLICY_CANDIDATES if os.path.exists(p)), None)
    if base_policy_path is None:
        raise SystemExit(
            "SL ベースポリシーが見つかりません: "
            + " / ".join(BASE_POLICY_CANDIDATES)
            + "\n先に以下を実行してください:\n"
            "  1) python data_builder.py --out data_v3 --workers <N>\n"
            "  2) python supervised_trainer.py --data data_v3"
        )

    # MJ_FRESH_START=1 で過去の PPO チェックポイントを無視して SL から始める。
    # 壊れたデータセット由来の重みを誤って拾わないための明示的なスイッチ。
    FRESH_START = os.environ.get("MJ_FRESH_START", "0") == "1"

    loaded_payloads: dict[str, object] = {}

    def load_policy(path):
        payload, state = load_policy_state(path)
        loaded_payloads[path] = payload
        return state

    resume_path = None
    current_phase = 1

    if not FRESH_START:
        for p in [3, 2, 1]:
            latest_files = glob.glob(f"smart_mahjong_ppo_latest_phase{p}_iter*.pth")
            latest_files.sort(key=os.path.getmtime, reverse=True)

            candidates = []
            if latest_files:
                candidates.append(latest_files[0])

            candidates.extend(
                [f"smart_mahjong_ppo_TRUE_BEST_phase{p}.pth", f"smart_mahjong_ppo_best_phase{p}.pth"]
            )

            found_path = next((path for path in candidates if os.path.exists(path)), None)
            if found_path:
                resume_path = found_path
                current_phase = p
                break
    else:
        print(" -> [Info] MJ_FRESH_START=1: 過去の PPO チェックポイントを無視して SL から開始します")

    if resume_path:
        model.load_state_dict(load_policy(resume_path))
        print(
            f" -> [Info] レジューム（断点続行）: Phase {current_phase} の履歴重み {resume_path} の検出・読み込みに成功しました"
        )

        if current_phase > 1:
            prev_phase = current_phase - 1
            sl_candidates = [
                f"smart_mahjong_ppo_TRUE_BEST_phase{prev_phase}.pth",
                f"smart_mahjong_ppo_latest_phase{prev_phase}.pth",
            ]
            sl_resume_path = next((path for path in sl_candidates if os.path.exists(path)), base_policy_path)
            if os.path.exists(sl_resume_path):
                sl_base_model.load_state_dict(load_policy(sl_resume_path))
                print(f" -> [Info] 動的SLベースライン: Phase {prev_phase} のモデルで初期化しました ({sl_resume_path})")
        else:
            if os.path.exists(base_policy_path):
                sl_base_model.load_state_dict(load_policy(base_policy_path))
                print(f" -> [Info] SLベースポリシーを読み込みました: {base_policy_path}")
    else:
        if os.path.exists(base_policy_path):
            model.load_state_dict(load_policy(base_policy_path))
            sl_base_model.load_state_dict(load_policy(base_policy_path))
            print(
                " -> [Info] 利用可能なチェックポイントが検出されませんでした。SLベースポリシーから全く新しい Phase 1 の学習を開始します"
            )

    # 【計器で判明】SL の value_head は PPO の起点として「無いより悪い」。
    # オフライン検証 (_oracle_probe.py, 11,984 サンプル, 時系列分割):
    #   SL の value_head をそのまま使った explained_var = -1.5297
    #   (残差の分散が回報の分散の 2.5 倍。ゼロを予測するほうがまだ良い)
    # 理由: SL の value 目標は「0.5*局収支/10000 + 0.5*終局順位点」という**絶対量**、
    # PPO の回報は telescope 済みの**中心化された差分**。単位も中心も違う。
    # ゼロ初期化なら少なくとも「平均を予測する」ところから始まる。
    if cli.reset_value_head:
        torch.nn.init.zeros_(model.value_head.weight)
        torch.nn.init.zeros_(model.value_head.bias)
        print(" -> [Init] value_head をゼロ初期化しました "
              "(SL の value 頭は GRP 回報に対して explained_var = -1.53)")

    # 【新增】共享内存 Phase，用于 Worker 节点动态提取塑形权重
    shared_phase = mp.Value("i", current_phase)

    phase_lr_map = {1: 1.5e-4, 2: 3e-5, 3: 1e-5}
    phase_kl_map = {1: 0.01, 2: 0.03, 3: 0.05}
    current_lr = cli.lr if cli.lr is not None else phase_lr_map[current_phase]
    current_kl = cli.kl_beta if cli.kl_beta is not None else phase_kl_map[current_phase]
    if cli.lr is not None or cli.kl_beta is not None:
        print(" -> [Config] CLI でフェーズ既定の学習率 / KL 係数を上書きしました")
    print(f" -> [Info] 現在のシステム設定: Phase = {current_phase}, 学習率 = {current_lr}, KLペナルティ = {current_kl}")

    trainer = PPOKLPenaltyTrainer(
        model, sl_base_model, device, num_workers=NUM_WORKERS, lr=current_lr,
        kl_beta=current_kl, ppo_epochs=cli.ppo_epochs,
        sil_coef=cli.sil_coef, entropy_coef=cli.entropy_coef,
        gamma=cli.gamma, gae_lambda=cli.gae_lambda, adv_norm=cli.adv_norm
    )
    if cli.adv_norm != "batch":
        print(f" -> [Adv] advantage 正規化 = {cli.adv_norm} "
              "(batch は信号が弱くても更新幅が一定になる)")
    if cli.gamma != 1.0 or cli.gae_lambda != 0.95:
        print(f" -> [GAE] gamma={cli.gamma} lambda={cli.gae_lambda} "
              "(gamma<1 は信用割当の射程を縮めて分散を下げるが、"
              "目的関数が「最終順位の最大化」からずれる)")
    # 【修正】サンプリングは常に eval モード (Dropout 無効・BN は移動平均) で行う
    trainer.model.eval()
    ckpt_manager = CheckpointManager(max_keep=3)
    logger = TrainingLogger()

    dead_now, ref_norm, _ = diagnose_policy_head(trainer.model.state_dict())
    if dead_now:
        print(
            f"⚠️ [Head Check] 未学習の可能性がある出力行: "
            f"{[A.ACTION_NAMES[i] for i in dead_now]}\n"
            f"   (打牌行のノルム中央値 {ref_norm:.3f} の半分未満)\n"
            "   データセットに該当アクションのサンプルが含まれているか確認してください。"
        )
    else:
        print(f" -> [Head Check] 死行なし (打牌行のノルム中央値 {ref_norm:.3f})")

    trajectory_queue: mp.Queue = mp.Queue(maxsize=NUM_WORKERS * 4 * STEPS_PER_WORKER)

    # 【新增】建立集中式批量推理 IPC 通道
    request_queue: mp.Queue = mp.Queue()
    parent_pipes = []
    child_pipes = []
    for _ in range(NUM_WORKERS):
        p, c = mp.Pipe()
        parent_pipes.append(p)
        child_pipes.append(c)

    workers = []
    for i in range(NUM_WORKERS):
        proc = mp.Process(
            target=async_environment_worker,
            args=(
                i, request_queue, child_pipes[i], trajectory_queue, STEPS_PER_WORKER,
                shared_phase, reward_config,
            ),
        )
        proc.start()
        workers.append(proc)

    reward_history_window = []
    eval_rank_history = []

    ppo_loss_history = []
    reward_history = []
    entropy_history = []

    best_eval_rank = float("inf")
    best_eval_net = -float("inf")

    it = 0
    if resume_path:
        restored_it = restore_training_state(loaded_payloads.get(resume_path), trainer)
        if restored_it is not None:
            it = int(restored_it)
            print(
                f" -> [Info] 学習状態を復元しました (optimizer / kl_beta / RNG)。"
                f"第 {it} イテレーションから再開します"
            )
        else:
            match = re.search(r"_iter(\d+)\.pth", resume_path)
            if match:
                it = int(match.group(1))
                print(f" -> [Info] イテレーションカウントの復元: 第 {it} イテレーションから学習を再開します")
            else:
                print(
                    " -> [Warn] 旧形式のチェックポイントです。イテレーション番号が復元できないため、"
                    "ログの切り詰めをスキップします"
                )
                it = -1

    if it >= 0:
        logger.truncate_after(it)
    else:
        it = 0

    try:
        while True:
            if cli.max_iterations and it >= cli.max_iterations:
                print(f"\n*** 打ち切り: max-iterations {cli.max_iterations} に到達しました ***")
                break
            it += 1
            iteration_reward = 0.0
            added_steps = 0

            # [追加] 日常追跡指標
            total_hands, total_wins, total_deal_ins, total_shanten_reduction = 0, 0, 0, 0
            reward_parts_sum = dict.fromkeys(COMPONENTS, 0.0)
            finished_hanchan = 0

            import queue

            rollout_pbar = tqdm(
                total=TARGET_BUFFER_SIZE, desc=f"Iter [{it}] Phase {current_phase} Async Rollout", leave=False
            )
            while added_steps < TARGET_BUFFER_SIZE:
                # 1. Workerからの完全な軌跡データを収集（ノンブロッキング）
                while not trajectory_queue.empty():
                    step_data = trajectory_queue.get()
                    trainer.buffer.add(step_data["worker_id"], step_data)
                    iteration_reward += step_data["reward"]
                    added_steps += 1
                    rollout_pbar.update(1)

                    if step_data["done"] and "metrics" in step_data:
                        m = step_data["metrics"]
                        total_hands += m["hand_count"]
                        total_wins += m["win_count"]
                        total_deal_ins += m["deal_in_count"]
                        total_shanten_reduction += m["shanten_reduction"]
                        finished_hanchan += 1
                        for name, value in step_data.get("reward_parts", {}).items():
                            reward_parts_sum[name] = reward_parts_sum.get(name, 0.0) + value

                    if added_steps >= TARGET_BUFFER_SIZE:
                        break

                if added_steps >= TARGET_BUFFER_SIZE:
                    break

                # 2. 集中型GPUバッチ推論 (Central Batch Inference)
                requests = []
                try:
                    # 最大0.01秒ブロックして、少なくとも1つのリクエストを捕捉
                    req = request_queue.get(timeout=0.01)
                    requests.append(req)
                    # [追加] マイクロバッチ遅延 (Micro-Batching Delay): 強制的に0.002秒余分に待機し、大きなバッチを構成してGPUを最大限に活用する
                    while len(requests) < NUM_WORKERS:
                        try:
                            requests.append(request_queue.get(timeout=0.002))
                        except queue.Empty:
                            break
                except queue.Empty:
                    pass

                if requests:
                    # 【対戦相手プール】OPPONENT_MODE == "sl" のときは p0 以外の席を
                    # 凍結 SL ベースラインに打たせる。
                    # 四席とも同一方策だと平均順位は構造的に 2.50 で固定され、
                    # 「強くなった」という測定可能な信号が自己対局の内部に存在しない。
                    # 実測: kl 終値が 0.044→0.885 と大きくなるほど対 SL 評価は
                    # 2.57→3.20 と単調に悪化した (5 組の単変数対照)。
                    # 勾配は雑音ではなく一貫していたが、その一貫した方向は
                    # 「自分自身の現在の弱点を突く」方向であって強さではなかった。
                    req_groups = ([(requests, trainer.model)] if OPPONENT_MODE == "self" else
                                  [(g, m) for g, m in
                                   (([r for r in requests if r["hero"]], trainer.model),
                                    ([r for r in requests if not r["hero"]], sl_base_model)) if g])
                    for grp_reqs, grp_model in req_groups:
                        b_s2d = torch.tensor(np.array([r["state_2d"] for r in grp_reqs]), dtype=torch.float32, device=device)
                        b_cvec = torch.tensor(np.array([r["cond_vec"] for r in grp_reqs]), dtype=torch.float32, device=device)
                        b_seqh = torch.tensor(np.array([r["seq_hist"] for r in grp_reqs]), dtype=torch.int64, device=device)
                        b_mask = torch.tensor(np.array([r["mask"] for r in grp_reqs]), dtype=torch.float32, device=device)
                        _dispatch_batch(grp_reqs, grp_model, b_s2d, b_cvec, b_seqh, b_mask,
                                        device, parent_pipes)
                    requests = []

            rollout_pbar.close()

            # 【価値ウォームアップ】最初の N 回は方策を凍結して V だけ追いつかせる。
            was_value_only = trainer.value_only
            trainer.value_only = it <= VALUE_WARMUP
            if was_value_only and not trainer.value_only:
                print()
                print(f" -> [Warmup] 価値ウォームアップ {VALUE_WARMUP} イテレーションを終了。"
                      "方策の更新を開始します。")

            update_pbar = tqdm(total=trainer.ppo_epochs, desc=f"Iter [{it}] Phase {current_phase} Optim  ", leave=False)
            ppo_loss, avg_entropy = trainer.update_from_buffer(current_phase, mini_batch_size=512)
            update_pbar.update(trainer.ppo_epochs)
            update_pbar.close()

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            avg_reward = iteration_reward / TARGET_BUFFER_SIZE
            ppo_loss_history.append(ppo_loss)
            reward_history.append(avg_reward)
            entropy_history.append(avg_entropy)

            reward_history_window.append(avg_reward)
            if len(reward_history_window) > 500:
                reward_history_window.pop(0)

            # 計算日常監控指標 (Calculate daily tracking metrics)
            win_rate = total_wins / max(1, total_hands)
            deal_in_rate = total_deal_ins / max(1, total_hands)
            mean_shanten_red = total_shanten_reduction / max(1, total_hands)

            print(
                f"✅ Iter [{it:04d}] Phase {current_phase} | Loss: {ppo_loss:.4f} | R: {avg_reward:.4f} | Ent: {avg_entropy:.4f} | Win: {win_rate:.2%} | Deal-in: {deal_in_rate:.2%} | ΔShanten: +{mean_shanten_red:.2f} | ratio0: {trainer.last_first_epoch_ratio:.4f}"
            )
            if trainer.last_loss_parts:
                lp = trainer.last_loss_parts
                print("   [Loss] " + "  ".join(f"{k}={v:+.4f}" for k, v in lp.items())
                      + f"  (係数適用後 sil={trainer.sil_coef * lp['sil']:+.4f}"
                        f" kl={trainer.kl_beta * lp['kl']:+.4f}"
                        f" ent={-trainer.entropy_coef * avg_entropy:+.4f})")
            if getattr(trainer, "last_explained_var", None) is not None:
                print(f"   [Value] explained_var={trainer.last_explained_var:+.3f}  "
                      f"return: mean={trainer.last_return_mean:+.4f} std={trainer.last_return_std:.4f}  "
                      f"V(mean)={trainer.last_value_mean:+.4f}  "
                      f"adv_rms={trainer.last_adv_scale:.3f}")
            if abs(trainer.last_first_epoch_ratio - 1.0) > 0.02:
                print(
                    f"⚠️ [Sanity] 第0エポックの重要度比が {trainer.last_first_epoch_ratio:.4f} です "
                    "(期待値 1.00±0.02)。サンプリングと更新で状態表現か train/eval モードが食い違っています。"
                )
            per_hanchan = max(1, finished_hanchan)
            parts = {k: v / per_hanchan for k, v in reward_parts_sum.items()}
            print(
                "   [Reward] " + "  ".join(f"{k}={v:+.4f}" for k, v in parts.items())
                + f"  (半荘 {finished_hanchan} 局分の平均)"
            )
            logger.log_train(
                it, current_phase, ppo_loss, avg_reward, avg_entropy, win_rate,
                deal_in_rate, mean_shanten_red, parts,
            )

            # ==========================================
            # 評価とフェーズ移行ロジック
            # ==========================================
            if it % EVAL_INTERVAL == 0:
                print(f"\n--- [Eval] Iter {it}: 500輪定期評価を実行します ---")

                avg_rank, avg_net, win_r, deal_r = parallel_evaluate_against_sl(
                    trainer.model, sl_base_model, total_hanchan=EVAL_HANCHAN,
                    num_eval_workers=EVAL_WORKERS
                )

                eval_rank_history.append(avg_rank)

                print(
                    f"📊 [Eval Result] 平均順位: {avg_rank:.3f} | 半荘均浄勝素点: {avg_net:.1f} pt | 和了率: {win_r:.3%} | 放銃率: {deal_r:.3%}"
                )
                logger.log_eval(it, current_phase, avg_rank, avg_net, win_r, deal_r)

                if avg_rank < best_eval_rank or (avg_rank == best_eval_rank and avg_net > best_eval_net):
                    best_eval_rank = avg_rank
                    best_eval_net = avg_net
                    true_best_path = f"smart_mahjong_ppo_TRUE_BEST_phase{current_phase}.pth"
                    ckpt_manager.safe_save(
                        build_checkpoint(
                            trainer.model, trainer, current_phase, it, reward_config,
                            extra={"eval": {"rank": avg_rank, "net": avg_net,
                                            "win_rate": win_r, "deal_in_rate": deal_r}},
                        ),
                        true_best_path,
                    )
                    print(
                        f"     🏆 [True Best] 対SL評価の最高記録更新！(Rank: {avg_rank:.3f}, Net: {avg_net:.1f}) -> {true_best_path}"
                    )

                if it >= 1000:
                    # 【修正】旧判定は avg_reward の変動係数 std/|mean| を使っていたが、
                    # 自己対局では avg_reward が 0 付近を揺れるため分母が 0 に近づき、
                    # CV が発散して「プラトー」条件がほぼ永久に成立しなかった。
                    # 評価順位そのものの回帰直線 (傾き + 残差) で判定する。
                    k_val, resid_std = 1.0, float("inf")
                    if len(eval_rank_history) >= PLATEAU_WINDOW:
                        y = np.array(eval_rank_history[-PLATEAU_WINDOW:], dtype=np.float64)
                        x = np.arange(len(y), dtype=np.float64)
                        k_val, b_val = np.polyfit(x, y, 1)
                        resid_std = float(np.std(y - (k_val * x + b_val)))

                    is_plateau = abs(k_val) < PLATEAU_SLOPE_MAX and resid_std < PLATEAU_RESID_MAX
                    # 基线超越判定：以平均顺位（Avg Rank <= 2.40）为核心黄金指标，免除微小负素点死锁
                    exceed_sl = avg_rank <= RANK_TARGET or (
                        avg_rank <= RANK_TARGET_SOFT and avg_net > NET_TARGET_SOFT
                    )

                    print(
                        f"🔍 [Plateau Check] 順位の傾き |k|={abs(k_val):.4f} (<{PLATEAU_SLOPE_MAX}) | "
                        f"残差 σ={resid_std:.4f} (<{PLATEAU_RESID_MAX}) | "
                        f"直近 {PLATEAU_WINDOW} 回評価 | Rank={avg_rank:.3f} (<={RANK_TARGET})"
                    )

                    if is_plateau:
                        if current_phase == 1:
                            if exceed_sl:
                                print(
                                    "\n🌟 [Phase Transition] SLモデルを超越、かつプラトーに到達。Phase 2 (微調整) に移行します！"
                                )
                                current_phase = 2
                                shared_phase.value = current_phase  # 【更新】通知 Worker 更新权重
                                trainer.set_learning_rate(3e-5)
                                trainer.kl_beta = 0.03
                                best_eval_rank, best_eval_net = float("inf"), -float("inf")
                                eval_rank_history.clear()

                                print(
                                    "🔄 [Model Update] 評価用SLベースラインを Phase 1 の卒業モデルに動的更新します..."
                                )
                                sl_base_model.load_state_dict(trainer.model.state_dict())

                            else:
                                print(
                                    "\n⚠️ [Warning] SLモデル未超過でプラトーに到達（局所最適に陥落）。Phase 2への移行をブロックします！"
                                )
                                new_kl = max(0.005, trainer.kl_beta * 0.5)
                                print(
                                    f" -> KLペナルティ(kl_beta)を {trainer.kl_beta:.3f} から {new_kl:.3f} へ下調し、探索を促進します。"
                                )
                                trainer.kl_beta = new_kl
                                eval_rank_history.clear()

                        elif current_phase == 2:
                            # [修正] Phase 2からPhase 3への昇格は「実際の和了」で証明する必要がある
                            # 「流局聴牌罰符 (No-Ten Bappu)」だけでポイントを稼ぎ昇格する可能性を排除。和了率 >= 5% を強制
                            phase2_exceed = exceed_sl and (win_r >= PHASE2_WIN_RATE_MIN)
                            if phase2_exceed:
                                print(
                                    f"\n🌟 [Phase Transition] Phase 2 基準達成 (Rank:{avg_rank:.3f}, WinR:{win_r:.2%})。最終段階 Phase 3 を開始します！"
                                )
                                current_phase = 3
                                shared_phase.value = current_phase  # 【更新】通知 Worker 更新权重
                                trainer.set_learning_rate(1e-5)
                                trainer.kl_beta = 0.05
                                best_eval_rank, best_eval_net = float("inf"), -float("inf")
                                eval_rank_history.clear()

                                print(
                                    "🔄 [Model Update] 評価用SLベースラインを Phase 2 の卒業モデルに動的更新します..."
                                )
                                sl_base_model.load_state_dict(trainer.model.state_dict())
                            else:
                                print(
                                    f"\n⚠️ [Warning] Phase 2 でプラトーに到達しましたが、昇格基準未達です (Rank:{avg_rank:.3f}, WinR:{win_r:.2%})。"
                                )
                                new_kl = max(0.003, trainer.kl_beta * 0.7)
                                print(
                                    f" -> KLペナルティ(kl_beta)を {trainer.kl_beta:.4f} から {new_kl:.4f} へ引き下げ、攻撃・和了への探索を促進します！"
                                )
                                trainer.kl_beta = new_kl
                                eval_rank_history.clear()

                        elif current_phase == 3:
                            # [追加] Phase 3 最終卒業条件
                            # 対戦相手は Phase 2 の卒業モデル。同レベルの対戦では Rank 2.5 が引き分け。
                            # Rank <= 2.45 かつ 純スコア > 0 を達成し、純粋なRLがUkeireヒューリスティックモデルを確実に超えたことを証明する必要がある。
                            phase3_success = (avg_rank <= RANK_TARGET_SOFT) and (avg_net > 0)

                            if phase3_success:
                                print(
                                    f"\n👑 [Grand Finale] Phase 3 完璧にクリア！(Rank:{avg_rank:.3f}, Net:{avg_net:.1f}pt)。"
                                )
                                print(" -> 純粋な強化学習が Phase 2 ヒューリスティックモデルを成功裏に超え、AIは極致に達しました！")
                                final_model_path = "smart_mahjong_ppo_final_phase3_MASTER.pth"
                                ckpt_manager.safe_save(
                                    build_checkpoint(
                                        trainer.model, trainer, current_phase, it, reward_config
                                    ),
                                    final_model_path,
                                )
                                print(f" -> 最終マスターモデルを保存しました: {final_model_path}")
                                break
                            else:
                                print(
                                    f"\n⚠️ [Warning] Phase 3 がプラトーに達しましたが、Phase 2 のベースラインに勝てませんでした (Rank:{avg_rank:.3f}, Net:{avg_net:.1f}pt)。"
                                )
                                new_kl = max(0.001, trainer.kl_beta * 0.5)
                                print(f" -> KLペナルティを {new_kl:.4f} に引き下げ、モデルの探索能力を解放し、凡庸を拒否して学習を続行します！")
                                trainer.kl_beta = new_kl
                                eval_rank_history.clear()

            if it % 10 == 0:
                ckpt_manager.save_with_rotation(
                    build_checkpoint(trainer.model, trainer, current_phase, it, reward_config),
                    "smart_mahjong_ppo_latest",
                    current_phase,
                    it,
                )

    except KeyboardInterrupt:
        print("\n[Warn] 訓練がユーザーによって中断されました。(Training interrupted by user.)")
    finally:
        print("-> [Info] ワーカープロセスを終了しています...")
        for proc in workers:
            proc.terminate()
            proc.join(timeout=2.0)
