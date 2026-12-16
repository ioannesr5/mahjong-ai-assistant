"""
対局環境 (pymahjong) から特徴量 v2 の局面 (MahjongGameState) を作る。定義は 特征v2规格.md。

【なぜ環境の追跡 (mahjong_env._Seat) を使わず、エンジンの記録を直接読むか 2026-09-17】
環境の追跡は観測の差分から捨て牌や副露を復元している。調べると次の食い違いがあった:
  * 鳴かれた牌の検出 (called_away) が働いていない (エンジンの河には「鳴かれた」印が付いているのに空)
  * 暗槓を大明槓と取り違える (エンジンの表示 "3z**3z" が暗槓)
  * 立直の第 2 段階で、まだ河に出ていない宣言牌を捨て牌に数え、ツモ牌を消している
    (牌譜の立直サンプルは「宣言牌を打つ前、14 枚、ツモ牌あり」)
v1 の特徴量は評価の物差しなので触らない。v2 はエンジンの河 (牌・手出し/ツモ切り・鳴かれた・立直宣言・全体の通し番号) と
副露 (牌・取った位置・表示) を読んで作る。どれも全員に公開されている情報。

事件列は牌譜 (mjai) と同じ並びにする:
  打牌は通し番号の順 / 立直宣言は宣言牌の直前 / チー・ポン・大明槓は取った打牌の直後 /
  暗槓・加槓はその家の次の打牌の直前 / 槓で増えたドラ表示はその槓の直後
"""

from __future__ import annotations

from feature_extractor import DECISION_RESPONSE, DECISION_RIICHI, MahjongGameState, PlayerState, parse_tile

INF = 10**9


def meld_kind(f) -> str:
    """エンジンの副露 (CallGroup) の種類。type 属性は Python から読めないので表示と枚数から決める。

    実測した表示: チー "3p(4p)5p" / ポン "6z(6z)6z" / 大明槓 "(4s)4s4s" (牌は 4 枚) /
    暗槓 "3z**3z" / 加槓 "7m7m7m7m"
    """
    tiles = f.tiles
    s = f.to_string()
    if len(tiles) == 3:
        ids = {parse_tile(x.to_string())[0] for x in tiles}
        return "chi" if len(ids) == 3 else "pon"
    if len(tiles) != 4:
        raise ValueError(f"副露の枚数が想定外: {s}")
    if "**" in s:
        return "ankan"
    if "(" in s:
        return "minkan"
    return "kakan"


class EngineEventLog:
    """エンジンの記録から v2 の事件列を少しずつ作る。局の開始で reset、各手番の前に sync を呼ぶ。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.events: list[tuple] = []
        self.n_river = [0, 0, 0, 0]
        self.riichi_emitted = [False, False, False, False]
        self.kinds: list[list[str]] = [[], [], [], []]
        self.n_dora = 0
        self.used: set[tuple[int, int]] = set()

    def sync(self, table) -> None:
        new = []
        river = [list(table.players[s].get_river().river) for s in range(4)]
        first_new: dict[int, int] = {}
        for s in range(4):
            for i in range(self.n_river[s], len(river[s])):
                it = river[s][i]
                n = int(it.number)
                first_new.setdefault(s, n)
                # pymahjong の river[i].riichi は宣言牌以降の全捨牌で True のため、初回のみ積む
                if it.riichi and not self.riichi_emitted[s]:
                    self.riichi_emitted[s] = True
                    new.append(((n, 0.0), ("riichi", s, None, None)))
                new.append(((n, 1.0), ("discard", s, it.tile.to_string(), not it.fromhand)))
            self.n_river[s] = len(river[s])

        kan_keys = []
        for s in range(4):
            fu = list(table.players[s].get_fuuros())
            kinds = [meld_kind(f) for f in fu]
            for k, (f, kind) in enumerate(zip(fu, kinds)):
                prev = self.kinds[s][k] if k < len(self.kinds[s]) else None
                if prev == kind:
                    continue
                if prev is None and kind in ("chi", "pon", "minkan"):
                    taken = f.tiles[f.take].to_string()
                    tid = parse_tile(taken)[0]
                    cands = [(int(it.number), (o, i)) for o in range(4) if o != s
                             for i, it in enumerate(river[o])
                             if not it.remain and (o, i) not in self.used
                             and parse_tile(it.tile.to_string())[0] == tid]
                    if not cands:
                        raise ValueError(f"席 {s} の {kind} {f.to_string()} が取った捨て牌が河に見つからない")
                    num, key = max(cands)
                    self.used.add(key)
                    ev_key = (num, 2.0)
                    ev = ("call", s, taken, kind)
                    if kind == "minkan":
                        kan_keys.append(ev_key)
                elif (prev is None and kind == "ankan") or (prev == "pon" and kind == "kakan"):
                    ev_key = (first_new.get(s, INF), -1.0)
                    ev = ("call", s, f.tiles[0].to_string(), kind)
                    kan_keys.append(ev_key)
                else:
                    raise ValueError(f"席 {s} の副露 {k} の変化を解釈できない: {prev} -> {kind} ({f.to_string()})")
                new.append((ev_key, ev))
            self.kinds[s] = kinds

        n_active = int(table.n_active_dora)
        base = max(kan_keys) if kan_keys else (INF, 3.0)
        for k in range(self.n_dora, n_active):
            new.append(((base[0], base[1] + 0.1 + 0.001 * k),
                        ("dora", None, table.dora_indicator[k].to_string(), None)))
        self.n_dora = n_active
        new.sort(key=lambda x: x[0])
        self.events.extend(ev for _, ev in new)


def _apply_pending_kan(w, me, phase: int, pk, players, events) -> None:
    """搶槓 (phase 8..15) の応答: エンジンがまだ反映していない槓を、牌譜と同じく副露と事件列に入れる。"""
    from mahjong_env import OBS_LATEST_ACTION_TILE, TILE_ID_TO_STR

    t = w.env.t
    kind = "kakan" if phase < 12 else "ankan"
    try:
        sel_tile = t.get_selected_action_tile()
        tile = sel_tile.to_string() if sel_tile is not None else None
    except Exception:
        tile = None
    if not tile:
        obs = w.env.get_obs(me)
        latest = obs[OBS_LATEST_ACTION_TILE]
        if not latest.any():
            raise ValueError("搶槓の応答なのに観測に対象牌が無い")
        tile = TILE_ID_TO_STR[int(latest.argmax())]
    tid = parse_tile(tile)[0]

    actor = pk[0] if pk is not None else None
    if actor is None:
        try:
            actor = int(t.last_action.player)
        except Exception:
            actor = None
    if actor is None and kind == "kakan":
        for s, p in enumerate(players):
            if any(ty == "pon" and parse_tile(m[0])[0] == tid for m, ty in zip(p.melds, p.meld_types)):
                actor = s
                break
    if actor is None:
        raise ValueError("搶槓の槓宣言者を特定できない")

    p = players[actor]
    if kind == "kakan":
        idx = [k for k, (m, ty) in enumerate(zip(p.melds, p.meld_types))
               if ty == "pon" and parse_tile(m[0])[0] == tid]
        if idx:
            p.melds[idx[0]] = p.melds[idx[0]] + [tile]
            p.meld_types[idx[0]] = "kakan"
    elif not any(ty == "ankan" and parse_tile(m[0])[0] == tid for m, ty in zip(p.melds, p.meld_types)):
        p.melds.append([tile] * 4)
        p.meld_types.append("ankan")
        p.meld_taken.append(None)
    last = events[-1] if events else None
    if not (last and last[0] == "call" and last[1] == actor and last[3] == kind):
        events.append(("call", actor, tile, kind))


def build_state_v2(w) -> MahjongGameState:
    """MultiAgentMahjongEnvWrapper の現在の手番の局面を v2 の形で作る (w.v2_log は同期済みであること)。"""
    t = w.env.t
    me = w.current_player
    players = []
    for s in range(4):
        pl = t.players[s]
        river = list(pl.get_river().river)
        rt = [i for i, it in enumerate(river) if it.riichi]
        if bool(pl.riichi) and not rt and w._decision_type() != DECISION_RIICHI:
            raise ValueError(f"席 {s} は立直中なのに河に宣言牌の印が無い")
        melds, types, taken = [], [], []
        for f in pl.get_fuuros():
            kind = meld_kind(f)
            melds.append([x.to_string() for x in f.tiles])
            types.append(kind)
            taken.append(None if kind == "ankan" else f.tiles[f.take].to_string())
        players.append(PlayerState(
            seat=s, score=int(pl.score),
            discards=[it.tile.to_string() for it in river],
            is_tsumogiri=[not it.fromhand for it in river],
            melds=melds, meld_types=types,
            is_riichi=bool(rt), riichi_turn=rt[0] if rt else -1,
            discard_called=[not it.remain for it in river],
            meld_taken=taken,
        ))

    decision = w._decision_type()
    events = list(w.v2_log.events)
    last_tile = last_actor = None
    n_dora = int(t.n_active_dora)
    if decision == DECISION_RESPONSE:
        # 【加槓のドラ 2026-09-17】天鳳では加槓のドラはその家の打牌の後にめくれる。環境はその打牌への応答を
        # 訊く時点で既にめくっているが、牌譜の応答サンプルは打牌の直後に作られ、ドラはまだ無い。
        # 応答の局面では末尾のドラ事件を外して牌譜に合わせる (外さないと対象牌が「通過済み」に数えられる)
        while events and events[-1][0] == "dora":
            events.pop()
            n_dora -= 1   # 表示牌の一覧からも外す (可視枚数を牌譜と揃える)
        phase = int(t.get_phase())
        if 8 <= phase < 16:
            _apply_pending_kan(w, me, phase, getattr(w, "_pending_kan", None), players, events)
        for ev in reversed(events):
            if ev[0] == "discard" or (ev[0] == "call" and ev[3] in ("kakan", "ankan")):
                last_actor, last_tile = ev[1], ev[2]
                break
        if last_tile is None:
            raise ValueError("応答の対象になる打牌・加槓が事件列に無い")
    drawn = None
    if decision == DECISION_RIICHI:
        # 立直の第 2 段階: エンジンの手はまだ 14 枚で宣言牌は河に無い。ツモ牌は打牌の記録時に消えるので控えを使う
        drawn = w._drawn_before_discard.get(me)
    elif decision != DECISION_RESPONSE:
        eng_hand = list(t.players[me].hand)
        after_call = bool(events and events[-1][0] == "call" and events[-1][1] == me
                          and events[-1][3] in ("chi", "pon"))
        if len(eng_hand) % 3 == 2 and not after_call:
            drawn = eng_hand[-1].to_string()
        else:
            drawn = w._drawn_tile.get(me)

    return MahjongGameState(
        self_seat=me,
        players=players,
        closed_hand=[x.to_string() for x in t.players[me].hand],
        dora_indicators=[t.dora_indicator[k].to_string() for k in range(n_dora)],
        round_wind=w.bakaze,
        self_wind=(me - w.oya) % 4,
        honba=int(t.honba),
        kyotaku=int(t.riichibo),
        tiles_left=int(t.get_remain_tile()),
        is_all_last=(w.bakaze == 1 and w.kyoku == 4),
        discard_events=[],
        decision_type=decision,
        last_action_tile=last_tile,
        last_action_actor=last_actor,
        drawn_tile=drawn,
        events=events,
    )
