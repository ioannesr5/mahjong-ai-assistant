"""danger 頭の予測を **真の危険度** に差し替えられるようにする。

【何を測るためか 2026-08-29】
λ=20 (予測 danger) は確立した (-0.0331, p=0.0067)。次に投資すべき場所を決めるには
「残りの伸び代のうち、どれだけが *隠れ状態の推定精度* にあるか」を知る必要がある。

そこで評価中に他家の手牌から待ちを直に計算し、頭の出力の代わりに使う。
これは打ち手としては反則だが、**この 1 つの信号の上界**としては正しい。
上界が大きければ danger 頭に投資する価値がある。小さければ余地は別にある。

【なぜ wrapper の外でやるか】
wrapper は jit.trace されており入力は 3 つに固定されている。真の危険度は
env から取るので、trace の外 (評価ループ) で logit を引くほうが素直。

【λ の量綱がまるで違うことに注意】
予測 danger は sigmoid の和で中央値 0.0012 / 95% 0.106 しか出ない。
真の危険度は「聴牌かつ待ち牌」なので 1 家あたり 0.6 (非立直) か 1.0 (立直)、
3 家ぶんで最大 3.0。つまり **同じ λ でも約 1000 倍強い**。
予測側の λ=20 に対応するのは真値側の λ≈0.02〜0.05 のあたりで、
実際に効かせたい範囲 (logit 差 0.16〜2.27 を覆す) は λ = 0.2〜3。
ここを間違えると過剰修正になり「オラクルは効かない」という偽の陰性が出る。

真値のラベル定義は mjai_parser._oracle_labels と厳密に同じにしてある
(待ち牌 x 立直なら 1.0 / 非立直なら 0.6)。「頭が自分のラベルを完璧に
当てられたら」の上界を測るため。
"""
from __future__ import annotations

import io
import re
import sys

PATH = "rl_ppo_trainer.py"

HELPER = """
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
        w = waits_of_hand(shanten_calc, hand, melds)
        if w.any():
            d += w * (1.0 if env.seats[seat].is_riichi else 0.6)
    return d


"""

OLD_DEF = "def evaluation_worker(worker_id, rl_sd, sl_sd, num_hanchan, result_queue, eval_sample=False,"


def main() -> None:
    s = io.open(PATH, encoding="utf-8").read()
    if "_true_danger34" in s:
        print("既に適用済み")
        sys.exit(1)

    # 1. 補助関数を evaluation_worker の直前に置く
    assert s.count(OLD_DEF) == 1
    s = s.replace(OLD_DEF, HELPER.lstrip("\n") + OLD_DEF)

    # 2. worker の引数
    # 引数の引き回し。空白の数に依存しないよう行単位で当てる
    # (巡目門の patch を当てた後かどうかで字下げが変わるため)。
    #
    # 【当ててはいけない場所がある】
    # PolicyInferenceWrapper の __init__ と、その構築行にも同じ字面が出るが、
    # wrapper は oracle を受け取らない (真値は env から取るので trace の外で引く)。
    # そこで「直前の def が何か」を見て、worker と parallel_evaluate だけに当てる。
    lines = s.split(chr(10))
    hits = 0
    cur = ""
    for i, ln in enumerate(lines):
        m = re.match(r"\s*def\s+(\w+)", ln)
        if m:
            cur = m.group(1)
        st = ln.strip()
        ind = ln[: len(ln) - len(ln.lstrip())]
        if st == "gate_threshold: float = 0.5):" and cur in (
                "evaluation_worker", "parallel_evaluate_against_sl"):
            lines[i] = (ind + "gate_threshold: float = 0.5," + chr(10)
                        + ind + "oracle_danger_lambda: float = 0.0):")
            hits += 1
        elif st == "riichi_bias, call_bias, gate_threshold))":
            # args=(...) のタプル。閉じ括弧が 2 つなのが目印。
            lines[i] = (ind + "riichi_bias, call_bias, gate_threshold," + chr(10)
                        + ind + "oracle_danger_lambda))")
            hits += 1
    s = chr(10).join(lines)
    if hits != 3:
        print(f"引数の引き回しが {hits}/3 しか当たらない。巡目門の patch が先か?")
        sys.exit(1)

    # 3. 評価ループで p0 の logit を引く
    old_loop = """        with torch.no_grad():
            if current_player == 0:
                p_out, _ = traced_rl(s_2d, c_vec, seq_h)
            else:
                p_out, _ = opp_models[current_player - 1](s_2d, c_vec, seq_h)"""
    new_loop = """        with torch.no_grad():
            if current_player == 0:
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
                p_out, _ = opp_models[current_player - 1](s_2d, c_vec, seq_h)"""
    assert s.count(old_loop) == 1
    s = s.replace(old_loop, new_loop)

    # 4. shanten 計算器を worker の頭で 1 度だけ作る
    old_env = "    env = MultiAgentMahjongEnvWrapper()\n    device = torch.device(\"cpu\")"
    new_env = ("    env = MultiAgentMahjongEnvWrapper()\n"
               "    device = torch.device(\"cpu\")\n"
               "    from mahjong.shanten import Shanten\n"
               "    _shanten_for_oracle = Shanten()")
    assert s.count(old_env) == 1
    s = s.replace(old_env, new_env)

    # 5. CLI
    s = s.replace(
        '    ap.add_argument("--gate-threshold", type=float, default=0.5,',
        '    ap.add_argument("--oracle-danger-lambda", type=float, default=0.0,\n'
        '                    help="danger 頭の予測ではなく **真の危険度** で logit を引く。"\n'
        '                         "この 1 信号の上界を測るためのもので、打ち手としては反則。"\n'
        '                         "真値は 1 家あたり 0.6/1.0 なので予測側とは量綱が約 1000 倍違う。"\n'
        '                         "効かせたい範囲は 0.2 〜 3。")\n'
        '    ap.add_argument("--gate-threshold", type=float, default=0.5,')
    s = s.replace(
        "            gate_threshold=cli.gate_threshold)",
        "            gate_threshold=cli.gate_threshold,\n"
        "            oracle_danger_lambda=cli.oracle_danger_lambda)")

    io.open(PATH, "w", encoding="utf-8").write(s)
    print("適用した")


if __name__ == "__main__":
    main()
