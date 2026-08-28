"""推論時のつまみを 2 つ足し、danger 補正の赤 5 抜けを直す。

【なぜ「つまみ」なのか 2026-08-28】
この計画で唯一まともに動く最適化器は「対局評価に対する手掃き」である。
評価の分解能は対応をつけても SE 0.017 (3,200 半荘) が限界で、
この信号で調整できる自由度は **せいぜい数個** しかない。
PPO も AWR も百万単位の parameter をこの信号で動かそうとして失敗した。
lambda 1 個の探索が効いたのは、次元が信号に見合っていたからである。

だから次に試すのも 1 個ずつの scalar にする:
  --riichi-bias  立直宣言 (48) の logit に足す定数
  --call-bias    鳴き (37..47) の logit に足す定数
どちらも人間の平均から学んだ SL が持つ偏りを、1 次元で正す試み。

【赤 5 の抜け】
これまでの補正は d34 (34 牌) を作って 34..53 を 0 で埋めていた。
だが 34..36 は DISCARD_RED_5M/5P/5S であり、**赤 5 を切るときだけ
danger 罰が掛からなかった**。lambda=20 は赤 5 を切る方向にわずかに
偏っていたことになる。赤 5 は牌としては 5m/5p/5s (index 4/13/22) なので
その危険度を写す。
"""
from __future__ import annotations

import io
import sys

PATH = "rl_ppo_trainer.py"

OLD_INIT = '''    def __init__(self, model, danger_lambda: float = 0.0, gate: str = "none"):
        super().__init__()
        self.model = model
        self.danger_lambda = float(danger_lambda)
        self.gate = gate
'''

NEW_INIT = '''    def __init__(self, model, danger_lambda: float = 0.0, gate: str = "none",
                 riichi_bias: float = 0.0, call_bias: float = 0.0):
        super().__init__()
        self.model = model
        self.danger_lambda = float(danger_lambda)
        self.gate = gate
        # 定数の偏りは 54 次元の buffer 1 本にまとめる。jit.trace を通すので
        # 索引代入ではなく、作り置きしたベクトルを足す形にする。
        bias = torch.zeros(A.N_ACTIONS, dtype=torch.float32)
        bias[A.RIICHI] = float(riichi_bias)
        for i in range(A.CHI_START, A.KAN_END):
            bias[i] = float(call_bias)
        self.register_buffer("action_bias", bias)
        self.has_bias = bool(riichi_bias != 0.0 or call_bias != 0.0)
'''

OLD_CORR = '''            # jit.trace を通すので、索引代入ではなく cat で作る
            pad = torch.zeros(p_out.shape[0], p_out.shape[1] - 34,
                              device=p_out.device, dtype=p_out.dtype)
            p_out = p_out - lam * torch.cat([d34.to(p_out.dtype), pad], dim=1)
        return p_out, v_head'''

NEW_CORR = '''            # 【赤 5 の抜けを直す 2026-08-28】34..36 は DISCARD_RED_5M/5P/5S で、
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
        return p_out, v_head'''


def main() -> None:
    s = io.open(PATH, encoding="utf-8").read()
    for old in (OLD_INIT, OLD_CORR):
        if s.count(old) != 1:
            print(f"当たらない (既に適用済み?): {old.splitlines()[0][:60]}")
            sys.exit(1)
    s = s.replace(OLD_INIT, NEW_INIT).replace(OLD_CORR, NEW_CORR)

    # import を足す
    if "\nimport actions as A\n" not in s:
        s = s.replace("\nimport numpy as np\n", "\nimport actions as A\nimport numpy as np\n", 1)

    # worker への引き回し
    s = s.replace(
        'def evaluation_worker(worker_id, rl_sd, sl_sd, num_hanchan, result_queue, eval_sample=False,\n'
        '                      danger_lambda: float = 0.0, gate: str = "none",\n'
        '                      seed_base: int | None = None):',
        'def evaluation_worker(worker_id, rl_sd, sl_sd, num_hanchan, result_queue, eval_sample=False,\n'
        '                      danger_lambda: float = 0.0, gate: str = "none",\n'
        '                      seed_base: int | None = None,\n'
        '                      riichi_bias: float = 0.0, call_bias: float = 0.0):')
    s = s.replace(
        'rl_wrapper = PolicyInferenceWrapper(rl_model, danger_lambda, gate)',
        'rl_wrapper = PolicyInferenceWrapper(rl_model, danger_lambda, gate,\n'
        '                                       riichi_bias, call_bias)')
    s = s.replace(
        '                                 gate: str = "none", seed_base: int | None = None,\n'
        '                                 dump_path: str | None = None):',
        '                                 gate: str = "none", seed_base: int | None = None,\n'
        '                                 dump_path: str | None = None,\n'
        '                                 riichi_bias: float = 0.0, call_bias: float = 0.0):')
    s = s.replace(
        'args=(i, rl_sd, sl_sd, hanchan_per_worker, result_queue,\n'
        '                             eval_sample, danger_lambda, gate, seed_base)',
        'args=(i, rl_sd, sl_sd, hanchan_per_worker, result_queue,\n'
        '                             eval_sample, danger_lambda, gate, seed_base,\n'
        '                             riichi_bias, call_bias)')
    s = s.replace(
        '    ap.add_argument("--eval-dump", metavar="CSV", default=None,',
        '    ap.add_argument("--riichi-bias", type=float, default=0.0,\n'
        '                    help="立直宣言 (action 48) の logit に足す定数。"\n'
        '                         "正なら立直しやすく、負ならしにくくなる。")\n'
        '    ap.add_argument("--call-bias", type=float, default=0.0,\n'
        '                    help="鳴き (chi/pon/kan) の logit に足す定数。"\n'
        '                         "正なら鳴きやすく、負ならしにくくなる。")\n'
        '    ap.add_argument("--eval-dump", metavar="CSV", default=None,')
    s = s.replace(
        'gate=cli.gate, seed_base=cli.eval_seed, dump_path=cli.eval_dump)',
        'gate=cli.gate, seed_base=cli.eval_seed, dump_path=cli.eval_dump,\n'
        '            riichi_bias=cli.riichi_bias, call_bias=cli.call_bias)')

    io.open(PATH, "w", encoding="utf-8").write(s)
    print("適用した")


if __name__ == "__main__":
    main()
