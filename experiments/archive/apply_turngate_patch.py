"""danger 補正に「巡目の門」を足す。

【なぜ】lambda=20 は今まで **無条件** に掛かっていた。だが序盤は他家が
聴牌しているはずがなく、そこでの防御は和了率を捨てるだけの純損である。
実測でも lambda=20 は和了率を 0.99pt 落としている。

tenpai 門 (lambda x max P(他家聴牌)) が第一段で 2.4883 と当時 2 番目に良かったのは、
実質「誰か聴牌してから防ぐ」を近似していたからだと読める。
巡目で直に門を作るほうが素直で、しかも **cond_vec[14] = tiles_left/70** は
既に wrapper に届いているので特徴量の作り直しが要らない。

    進行度 progress = 1 - cond_vec[14]     局の初め 0 -> 流局 1

  gate="turn"       lambda_eff = lambda * progress            つまみ 1 個
  gate="turn_hard"  lambda_eff = lambda * [progress > T]      つまみ 2 個

【つまみを増やしすぎない】対局評価の分解能は 6,400 半荘で SE 0.012 しかない。
この信号で確実に探せる自由度は 1〜2 個で、それを越えると調整が雑音に乗る。
turn は 1 個、turn_hard は 2 個に収めてある。
"""
from __future__ import annotations

import io
import sys

PATH = "rl_ppo_trainer.py"

OLD_INIT = '''                 riichi_bias: float = 0.0, call_bias: float = 0.0):
        super().__init__()
        self.model = model
        self.danger_lambda = float(danger_lambda)
        self.gate = gate
'''
NEW_INIT = '''                 riichi_bias: float = 0.0, call_bias: float = 0.0,
                 gate_threshold: float = 0.5):
        super().__init__()
        self.model = model
        self.danger_lambda = float(danger_lambda)
        self.gate = gate
        self.gate_threshold = float(gate_threshold)
'''

OLD_GATE = '''                lam = lam * torch.tanh(v_head.float().reshape(-1, 1)).to(p_out.dtype)
'''
NEW_GATE = '''                lam = lam * torch.tanh(v_head.float().reshape(-1, 1)).to(p_out.dtype)
            elif self.gate == "turn":
                # cond_vec[14] = tiles_left/70。局が進むほど 1 に近づく進行度を作り、
                # それに比例して補正を強める。序盤は実質 0 になる。
                prog = (1.0 - cond_vec[:, 14:15].float()).clamp(0.0, 1.0)
                lam = lam * prog.to(p_out.dtype)
            elif self.gate == "turn_hard":
                # 閾値を越えてから一気に掛ける。turn (比例) との差を見るため。
                prog = (1.0 - cond_vec[:, 14:15].float())
                lam = lam * (prog > self.gate_threshold).to(p_out.dtype)
'''


def main() -> None:
    s = io.open(PATH, encoding="utf-8").read()
    for old in (OLD_INIT, OLD_GATE):
        if s.count(old) != 1:
            print(f"当たらない (既に適用済み?): {old.splitlines()[0][:60]}")
            sys.exit(1)
    s = s.replace(OLD_INIT, NEW_INIT).replace(OLD_GATE, NEW_GATE)

    s = s.replace(
        '                      seed_base: int | None = None,\n'
        '                      riichi_bias: float = 0.0, call_bias: float = 0.0):',
        '                      seed_base: int | None = None,\n'
        '                      riichi_bias: float = 0.0, call_bias: float = 0.0,\n'
        '                      gate_threshold: float = 0.5):')
    s = s.replace(
        'rl_wrapper = PolicyInferenceWrapper(rl_model, danger_lambda, gate,\n'
        '                                       riichi_bias, call_bias)',
        'rl_wrapper = PolicyInferenceWrapper(rl_model, danger_lambda, gate,\n'
        '                                       riichi_bias, call_bias, gate_threshold)')
    s = s.replace(
        '                                 dump_path: str | None = None,\n'
        '                                 riichi_bias: float = 0.0, call_bias: float = 0.0):',
        '                                 dump_path: str | None = None,\n'
        '                                 riichi_bias: float = 0.0, call_bias: float = 0.0,\n'
        '                                 gate_threshold: float = 0.5):')
    s = s.replace(
        '                             eval_sample, danger_lambda, gate, seed_base,\n'
        '                             riichi_bias, call_bias)',
        '                             eval_sample, danger_lambda, gate, seed_base,\n'
        '                             riichi_bias, call_bias, gate_threshold)')
    s = s.replace(
        '    ap.add_argument("--riichi-bias", type=float, default=0.0,',
        '    ap.add_argument("--gate-threshold", type=float, default=0.5,\n'
        '                    help="--gate turn_hard のとき、補正が効き始める進行度。"\n'
        '                         "進行度 = 1 - tiles_left/70 で、局の初めが 0、流局が 1。")\n'
        '    ap.add_argument("--riichi-bias", type=float, default=0.0,')
    s = s.replace(
        'riichi_bias=cli.riichi_bias, call_bias=cli.call_bias)',
        'riichi_bias=cli.riichi_bias, call_bias=cli.call_bias,\n'
        '            gate_threshold=cli.gate_threshold)')

    # --gate の選択肢に足す
    s = s.replace('choices=["none", "tenpai", "value"]',
                  'choices=["none", "tenpai", "value", "turn", "turn_hard"]')

    io.open(PATH, "w", encoding="utf-8").write(s)
    print("適用した")


if __name__ == "__main__":
    main()
