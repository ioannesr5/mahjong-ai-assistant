"""
ネットワーク定義とカスタム最適化器の唯一の定義場所 (Single definition site)

【リファクタリング】従来 supervised_trainer.py と rl_ppo_trainer.py に
同じモデル定義がコピーされており、片方だけ変更されると SL と RL で
別のネットワークを使う事故が起こり得た。ここに集約する。

アーキテクチャは凍結対象であり、本ファイルの内容は移設前と一字一句同一である:
  256x4x9 入力 -> 18 x FiLM-ResBlock(256ch) -> 1024 latent
  捨て牌系列 (72 token, vocab 273) -> 4 層 Transformer (embed 256)
  Cross-Attention 融合 -> policy(54) / value(1) / tenpai(3) / danger(102) / waits(102)
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.optimizer import Optimizer


class FiLMResBlock2D(nn.Module):
    def __init__(self, channels, cond_dim, dropout_p=0.15, res_scale=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout2d(p=dropout_p)
        self._no_dropout = dropout_p == 0.0
        self.film_gen = nn.Linear(cond_dim, channels * 2)
        self.res_scale = res_scale

    def forward(self, x, cond):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        if not self._no_dropout:
            out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        film_params = self.film_gen(cond).view(x.size(0), -1, 1, 1)
        gamma, beta = film_params.chunk(2, dim=1)
        out = (1.0 + gamma) * out + beta
        return F.relu((out * self.res_scale) + residual)


class DirectMLSafeTransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.nhead = nhead
        self.d_model = d_model
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self._no_dropout = dropout == 0.0

    def forward(self, src, key_mask_f=None, attn_bias=None):
        B, T, C = src.size()
        qkv = self.qkv(src)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            scores = scores + attn_bias
        if key_mask_f is not None:
            # key_mask_f: (B, 1, 1, T) — 有効位置が 1.0、パディングが 0.0
            scores = scores + (1.0 - key_mask_f) * -1e9
        attn_weights = F.softmax(scores, dim=-1)
        if not self._no_dropout:
            attn_weights = self.dropout1(attn_weights)
        attn_out = self.out_proj(torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, T, C))
        if not self._no_dropout:
            attn_out = self.dropout2(attn_out)
        src = self.norm1(src + attn_out)
        ff_in = F.relu(self.linear1(src))
        if not self._no_dropout:
            ff_in = self.dropout(ff_in)
        ff_out = self.linear2(ff_in)
        if not self._no_dropout:
            ff_out = self.dropout(ff_out)
        return self.norm2(src + ff_out)


def _build_v2_suit_equiv_tables(vocab_size: int = 991) -> tuple[torch.Tensor, torch.Tensor]:
    """v2 系列語彙 (0..990) を (花色等変な正規 ID, 花色 0/1/2 または -1) に写す表を作る。"""
    canon: dict[tuple, int] = {}
    canon_ids = []
    suits = []
    for tok in range(vocab_size):
        if tok < 272:
            tid, rest = tok // 8, tok % 8
            s = tid // 9 if tid < 27 else -1
            key = ("disc", tid % 9 if tid < 27 else tid, rest)
        elif tok < 952:
            x = tok - 272
            ctype, rest_c = x // 136, x % 136
            tid, r = rest_c // 4, rest_c % 4
            s = tid // 9 if tid < 27 else -1
            key = ("call", ctype, tid % 9 if tid < 27 else tid, r)
        elif tok < 956:
            s = -1
            key = ("riichi", tok - 952)
        elif tok < 990:
            tid = tok - 956
            s = tid // 9 if tid < 27 else -1
            key = ("dora", tid % 9 if tid < 27 else tid)
        else:
            s = -1
            key = ("pad",)
        if key not in canon:
            canon[key] = len(canon)
        canon_ids.append(canon[key])
        suits.append(s)
    return torch.tensor(canon_ids, dtype=torch.long), torch.tensor(suits, dtype=torch.long)


class DiscardSequenceEncoder(nn.Module):
    def __init__(self, vocab_size=273, embed_dim=256, num_heads=8, num_layers=4, max_len=100,
                 seq_dropout_p=0.1, seq_masked=False, suit_equiv=False):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.seq_masked = bool(seq_masked)
        self.suit_equiv = bool(suit_equiv)
        if suit_equiv:
            cids, suits = _build_v2_suit_equiv_tables(vocab_size)
            self.register_buffer("token_canon", cids)
            self.register_buffer("token_suit", suits)
            canon_vocab = int(cids.max().item()) + 1
            self.embedding = nn.Embedding(canon_vocab, embed_dim, padding_idx=int(cids[vocab_size - 1].item()))
            self.same_suit_bias = nn.Parameter(torch.zeros(num_layers, num_heads, 1, 1))
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=vocab_size - 1)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        if self.seq_masked:
            self.recency_emb = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        self.layers = nn.ModuleList(
            [DirectMLSafeTransformerLayer(embed_dim, num_heads, embed_dim * 4, dropout=seq_dropout_p)
             for _ in range(num_layers)]
        )

    def forward(self, x):
        seq_len = x.size(1)
        if not self.seq_masked:
            out = self.embedding(x) + self.pos_embedding[:, :seq_len, :]
            for layer in self.layers:
                out = layer(out)
            return out

        pad_id = self.vocab_size - 1
        non_pad = x != pad_id
        lengths = non_pad.long().sum(dim=1)
        # 全要素が pad の行があっても softmax が NaN にならないよう先頭 1 枠だけ保護する
        first_ok = non_pad[:, :1] | (~non_pad.any(dim=1, keepdim=True))
        safe = torch.cat([first_ok, non_pad[:, 1:]], dim=1)
        key_mask_f = safe.to(self.pos_embedding.dtype).unsqueeze(1).unsqueeze(1)  # (B,1,1,T)
        out_mask = non_pad.to(self.pos_embedding.dtype).unsqueeze(-1)            # (B,T,1)

        pos_idx = torch.arange(seq_len, device=x.device).unsqueeze(0)
        rec_idx = (lengths.unsqueeze(1) - 1 - pos_idx).clamp(min=0, max=self.max_len - 1)
        rec = F.embedding(rec_idx, self.recency_emb.squeeze(0))

        if self.suit_equiv:
            cx = F.embedding(x, self.token_canon.unsqueeze(-1)).squeeze(-1)
            tok_emb = self.embedding(cx)
            sx = F.embedding(x, self.token_suit.unsqueeze(-1)).squeeze(-1)
            same_suit = ((sx.unsqueeze(2) == sx.unsqueeze(1)) & (sx.unsqueeze(2) >= 0)).to(
                self.pos_embedding.dtype
            ).unsqueeze(1)
        else:
            tok_emb = self.embedding(x)
            same_suit = None

        out = (tok_emb + self.pos_embedding[:, :seq_len, :] + rec) * out_mask
        for idx, layer in enumerate(self.layers):
            bias = same_suit * self.same_suit_bias[idx].unsqueeze(0) if same_suit is not None else None
            out = layer(out, key_mask_f=key_mask_f, attn_bias=bias) * out_mask
        return out


class MahjongBeliefCrossAttention(nn.Module):
    def __init__(self, cnn_dim=1024, seq_dim=256, num_heads=8, dropout_p=0.1, seq_masked=False):
        super().__init__()
        self.seq_masked = bool(seq_masked)
        self.num_heads = num_heads
        self.cnn_dim = cnn_dim
        self.head_dim = cnn_dim // num_heads
        if self.seq_masked:
            self.q_proj = nn.Linear(cnn_dim, cnn_dim)
            self.k_proj = nn.Linear(seq_dim, cnn_dim)
            self.v_proj = nn.Linear(seq_dim, cnn_dim)
            self.out_proj = nn.Linear(cnn_dim, cnn_dim)
        else:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=cnn_dim, kdim=seq_dim, vdim=seq_dim, num_heads=num_heads, dropout=dropout_p, batch_first=True
            )
        self.norm = nn.LayerNorm(cnn_dim)
        self.dropout = nn.Dropout(dropout_p)
        self._no_dropout = dropout_p == 0.0

    def forward(self, cnn_query, seq_kv, key_mask_f=None):
        if not self.seq_masked:
            q = cnn_query.unsqueeze(1)
            attn_out, _ = self.cross_attn(q, seq_kv, seq_kv)
            return self.norm(cnn_query + self.dropout(attn_out.squeeze(1)))
        B, T, _ = seq_kv.size()
        q = self.q_proj(cnn_query).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(seq_kv).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(seq_kv).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if key_mask_f is not None:
            scores = scores + (1.0 - key_mask_f) * -1e9
        attn_w = F.softmax(scores, dim=-1)
        if not self._no_dropout:
            attn_w = self.dropout(attn_w)
        out = self.out_proj(torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B, self.cnn_dim))
        if not self._no_dropout:
            out = self.dropout(out)
        return self.norm(cnn_query + out)


# 終局順位点 (ウマ)。mjai_parser.FINAL_PLACEMENT_POINTS と同じ並び。
# 価値ヘッドを 4 way の順位分布にしたとき、期待値に戻すのに使う。
PLACEMENT_POINTS = (1.2, 0.3, -0.1, -1.8)

# 赤 5 の牌 id。5m=4, 5p=13, 5s=22。actions.py の 34..36 に対応する。
RED5_TILE_IDS = (4, 13, 22)

# 入力の版ごとの (入力通道, 条件次元, 系列語彙, 系列長)。特征v2规格.md 第六節
FEATURE_ARCH = {
    "v1": dict(input_channels=256, cond_dim=16, seq_vocab=273, seq_len=100),
    "v2": dict(input_channels=130, cond_dim=66, seq_vocab=991, seq_len=128),
}


def infer_arch_config(sd: dict) -> dict:
    """重みの形から構成を **入力の形まで含めて** 読み取る (人が旗で渡すと取り違える)。"""
    blocks = {int(k.split(".")[1]) for k in sd if k.startswith("res_blocks.")}
    is_modern = "rank_emb" in sd
    seq_masked = "seq_encoder.recency_emb" in sd
    if is_modern:
        return dict(
            arch_kind="v2_modern",
            input_channels=int(sd["stem_suit.weight"].shape[1]),
            cond_dim=int(sd["res_blocks.0.film_gen.weight"].shape[1]),
            seq_vocab=int(sd["seq_encoder.token_canon"].shape[0]),
            seq_len=int(sd["seq_encoder.pos_embedding"].shape[1]),
            num_blocks=len(blocks),
            value_classes=int(sd["value_head.weight"].shape[0]),
            dealin_head=any(k.startswith("aux_dealin.") for k in sd),
            outcome_head=any(k.startswith("aux_outcome.") for k in sd),
            seq_masked=seq_masked,
        )
    seq_dropout_p = 0.0 if seq_masked else 0.1
    return dict(
        arch_kind="legacy",
        input_channels=int(sd["conv_init.weight"].shape[1]),
        cond_dim=int(sd["res_blocks.0.film_gen.weight"].shape[1]),
        seq_vocab=int(sd["seq_encoder.embedding.weight"].shape[0]),
        seq_len=int(sd["seq_encoder.pos_embedding"].shape[1]),
        num_blocks=len(blocks),
        value_classes=int(sd["value_head.weight"].shape[0]),
        spatial_heads=any(k.startswith("tile_ctx.") for k in sd),
        dealin_head=any(k.startswith("aux_dealin.") for k in sd),
        outcome_head=any(k.startswith("aux_outcome.") for k in sd),
        seq_masked=seq_masked,
        seq_dropout_p=seq_dropout_p,
    )


def build_model_from_config(cfg: dict, **overrides) -> nn.Module:
    """infer_arch_config の返り値から対応するモデルを構築する。"""
    kw = dict(cfg)
    kind = kw.pop("arch_kind", "legacy")
    kw.update(overrides)
    if kind == "v2_modern":
        kw.pop("spatial_heads", None)
        return MahjongTileNetV2(**kw)
    return SmartMahjongMultiTaskNet(**kw)


def feature_version_of(cfg: dict) -> str:
    """構成から入力の版 ("v1" / "v2") を決める。どちらにも合わなければ例外 (黙って別の抽出器を使わない)。"""
    key = {k: cfg[k] for k in ("input_channels", "cond_dim", "seq_vocab", "seq_len")}
    for version, arch in FEATURE_ARCH.items():
        if key == arch:
            return version
    raise ValueError(f"入力の形 {key} はどの特徴量の版にも合わない")


class SmartMahjongMultiTaskNet(nn.Module):
    """
    【value_classes について 2026-08-31】既定の 1 は従来どおりのスカラー回帰で、
    既存のチェックポイント (sl_baseline_frozen.pth など) がそのまま読める。
    4 を渡すと価値ヘッドが **順位 4 分類** になる (第二十九章 第 5 項)。

    なぜ変えるか: 局収支は本質的に予測できない (オラクルでも explained variance
    +0.003)。一方 V(s) と順位点の相関は 0.554 あり、「情勢」の把握には効いている。
    だから目標を「予測できない局収支」から「予測できる順位分布」に移す。

    出力の形は (B, value_classes) で、既定の 1 では (B, 1) ——
    つまり **既定では今までと 1 ビットも変わらない**。
    4 のときの期待順位点は expected_placement() で取る。
    """

    def __init__(self, input_channels=256, cond_dim=16, seq_vocab=273, num_blocks=18,
                 dropout_p=0.30, value_classes=1, spatial_heads=False,
                 spatial_ctx=64, spatial_width=64, dealin_head=False,
                 outcome_head=False, seq_len=100, seq_dropout_p=None, seq_masked=False,
                 arch_kind: str = "legacy"):
        super().__init__()
        self.value_classes = value_classes
        self.spatial_heads = spatial_heads
        self.seq_vocab = seq_vocab
        self.seq_masked = bool(seq_masked)
        if seq_dropout_p is None:
            seq_dropout_p = 0.0 if self.seq_masked else 0.1
        self.register_buffer("_placement_pts", torch.tensor(PLACEMENT_POINTS, dtype=torch.float32), persistent=False)
        self.conv_init = nn.Conv2d(input_channels, 256, kernel_size=3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(256)
        self.res_blocks = nn.ModuleList(
            [FiLMResBlock2D(256, cond_dim, dropout_p, res_scale=0.1) for _ in range(num_blocks)]
        )

        self.cnn_proj = nn.Sequential(nn.Linear(256 * 4 * 9, 1024), nn.LayerNorm(1024), nn.ReLU(inplace=True))
        self.seq_encoder = DiscardSequenceEncoder(vocab_size=seq_vocab, embed_dim=256, num_heads=8, num_layers=4,
                                                  max_len=seq_len, seq_dropout_p=seq_dropout_p,
                                                  seq_masked=self.seq_masked)
        self.cross_attention = MahjongBeliefCrossAttention(
            cnn_dim=1024, seq_dim=256, num_heads=8,
            dropout_p=0.0 if self.seq_masked else dropout_p, seq_masked=self.seq_masked,
        )
        self.fusion_fc = nn.Sequential(
            nn.Linear(1024, 1024), nn.LayerNorm(1024), nn.ReLU(inplace=True), nn.Dropout(p=dropout_p)
        )

        self.value_head = nn.Linear(1024, value_classes)

        def build_aux_mlp(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Linear(256, out_dim)
            )

        self.aux_tenpai = build_aux_mlp(1024, 3)      # 牌に紐付かないので常に MLP
        self.has_dealin_head = dealin_head
        self.has_outcome_head = outcome_head
        if outcome_head:
            # 【第二十九章 第 5 項】局の結末 4 分類。
            # 0=自分の和了 1=自分の放銃 2=他家の和了 3=流局。
            # 局収支 (予測不能) の代わりに、押し引きに直接効く
            # 「この局がどう終わるか」を予測させる。牌に紐付かないので MLP。
            self.aux_outcome = nn.Sequential(
                nn.Linear(1024, 256), nn.LayerNorm(256), nn.ReLU(inplace=True),
                nn.Linear(256, 4),
            )

        if not spatial_heads:
            self.policy_out = nn.Linear(1024, 54)
            self.aux_danger = build_aux_mlp(1024, 102)
            self.aux_waits = build_aux_mlp(1024, 102)
        else:
            # 【第二十九章 第 1 項 = 逐牌の空間ヘッド 2026-08-31】
            #
            # 従来は (256,4,9) を flatten して 9216 -> 1024 に潰したあと、
            # 線形層で 34 牌ぶんの出力を **作り直して** いた。
            # だが 4x9 の 36 マスのうち 34 マスがそのまま 34 種の牌である
            # (feature_extractor が (256,34) を (256,36) にパディングして
            #  (256,4,9) に reshape している)。
            # 打牌 logit も danger も waits も逐牌の量なので、位置を潰してから
            # 作り直すのは明らかな不整合。AlphaZero 系の方策ヘッドが 1x1 conv を
            # 使うのと同じ理屈で、ここは畳み込みで出すのが素直。
            #
            # 【大域文脈を混ぜる理由】捨て牌の系列は seq_encoder -> cross_attention
            # を通って **hidden にしか入っていない**。trunk の特徴地図だけを見る頭は
            # 筋・振聴・一発といった系列由来の情報を失う。
            # 第十三段でこれを凍結 trunk 上で測ったところ、
            #   B (地図だけの 1x1 conv)      p@1 0.1254
            #   C (地図 + hidden の大域条件) p@1 0.1340
            # と、大域を混ぜたほうが明確に良かった。ほぼ無料なので必ず混ぜる。
            #
            # 【1 層でなく 2 層にする理由】第十三段で、凍結 trunk の上では
            # 線形な 1x1 conv は MLP 頭に届かなかった。再学習では trunk 側が
            # 適応するので事情は変わるが、64 幅の中間層は 2 万パラメータ程度で
            # ほぼ無料なので、頭が弱すぎる側の失敗を潰しておく。
            #
            # 【FLOPs】36 マス x (320->64->3) ≒ 74k MAC に対し、
            # 従来の MLP は 1024*256 + 256*102 ≒ 288k MAC。**むしろ減る**。
            self.tile_ctx = nn.Linear(1024, spatial_ctx)
            cin = 256 + spatial_ctx

            def build_tile_head(out_ch):
                return nn.Sequential(
                    nn.Conv2d(cin, spatial_width, 1), nn.ReLU(inplace=True),
                    nn.Conv2d(spatial_width, out_ch, 1),
                )

            # ch0 = 34 種の打牌、ch1 = 赤 5 の 3 手 (5m/5p/5s の位置だけ読む)
            self.policy_tile = build_tile_head(2)
            self.policy_other = nn.Linear(1024, 17)    # 鳴き/立直/和了/pass
            self.aux_danger = build_tile_head(3)       # 3 家 x 34 = 102
            self.aux_waits = build_tile_head(3)

        if dealin_head:
            # 【第二十九章 第 3 項】放銃したときに払う点数の回帰。
            # 出力は **log1p(点数/1000)**。素の点数で回帰すると
            # 満貫以上の裾 (実測で最大 18,000、中央は 3,900) が損失を支配し、
            # 頻度の高い 1,000〜3,900 の刻みが潰れる。
            # 対数にすると「倍率の誤差」を等しく罰することになり、
            # 押し引きの判断で意味を持つのもそちら側の尺度である。
            self.aux_dealin = (build_tile_head(3) if spatial_heads
                               else build_aux_mlp(1024, 102))

    def forward(self, state_2d, cond_vec, seq_hist, rl_mode=False, want_dealin=False):
        """want_dealin=True のときだけ 6 つ目に放銃点数を返す。

        【なぜ既定を 5 つ組のままにするか 2026-08-31】呼び出し箇所が 20 以上あり、
        jit.trace も既定で走る。既定の戻り値を変えると全部を書き換えることになる。
        SL の学習だけが 6 つ目を要るので、そこだけ旗を立てる。
        """
        out = F.relu(self.bn_init(self.conv_init(state_2d)))
        for block in self.res_blocks:
            out = block(out, cond_vec)
        out_flat = out.view(out.size(0), -1)

        cnn_query = self.cnn_proj(out_flat)
        seq_kv = self.seq_encoder(seq_hist)
        if self.seq_masked:
            pad_id = self.seq_vocab - 1
            non_pad = seq_hist != pad_id
            first_ok = non_pad[:, :1] | (~non_pad.any(dim=1, keepdim=True))
            safe = torch.cat([first_ok, non_pad[:, 1:]], dim=1)
            key_mask_f = safe.to(cnn_query.dtype).unsqueeze(1).unsqueeze(1)
            fused = self.cross_attention(cnn_query, seq_kv, key_mask_f=key_mask_f)
        else:
            fused = self.cross_attention(cnn_query, seq_kv)
        hidden = self.fusion_fc(fused)

        v_head = self.value_head(hidden).to(torch.float32)
        hidden_aux = hidden.detach() if rl_mode else hidden
        aux_t = self.aux_tenpai(hidden_aux).to(torch.float32)

        if not self.spatial_heads:
            p_out = self.policy_out(hidden).to(torch.float32)
            aux_d = self.aux_danger(hidden_aux).to(torch.float32)
            aux_w = self.aux_waits(hidden_aux).to(torch.float32)
            if want_dealin:
                extra = [self.aux_dealin(hidden_aux).to(torch.float32)] if self.has_dealin_head else []
                if self.has_outcome_head:
                    extra.append(self.aux_outcome(hidden_aux).to(torch.float32))
                return (p_out, v_head, aux_t, aux_d, aux_w, *extra)
            return p_out, v_head, aux_t, aux_d, aux_w

        # --- 逐牌の空間ヘッド ---------------------------------------------
        # 大域文脈 (系列を含む) を全マスに配ってから畳み込む。
        b = out.size(0)
        g = self.tile_ctx(hidden)[:, :, None, None].expand(-1, -1, 4, 9)
        feat = torch.cat([out, g], dim=1)

        pt = self.policy_tile(feat).reshape(b, 2, 36)
        # 牌 id i は平坦化して i 番目。末尾 2 マスは常にパディングなので捨てる。
        p_tile = pt[:, 0, :34]
        p_red = pt[:, 1, list(RED5_TILE_IDS)]          # 5m / 5p / 5s の位置だけ
        p_out = torch.cat(
            [p_tile, p_red, self.policy_other(hidden)], dim=1
        ).to(torch.float32)

        # 補助頭は rl_mode で幹を切る。地図側も切らないと切り離しにならない。
        if rl_mode:
            out_aux = out.detach()
            g_aux = self.tile_ctx(hidden_aux)[:, :, None, None].expand(-1, -1, 4, 9)
            feat_aux = torch.cat([out_aux, g_aux], dim=1)
        else:
            feat_aux = feat
        take34 = lambda z: z.reshape(b, 3, 36)[:, :, :34].reshape(b, 102).to(torch.float32)
        aux_d = take34(self.aux_danger(feat_aux))
        aux_w = take34(self.aux_waits(feat_aux))
        if want_dealin:
            extra = [take34(self.aux_dealin(feat_aux))] if self.has_dealin_head else []
            if self.has_outcome_head:
                extra.append(self.aux_outcome(hidden_aux).to(torch.float32))
            return (p_out, v_head, aux_t, aux_d, aux_w, *extra)
        return p_out, v_head, aux_t, aux_d, aux_w

    def expected_placement(self, v_head: torch.Tensor) -> torch.Tensor:
        """価値ヘッドの出力 (B, value_classes) -> 期待順位点 (B, 1)。

        value_classes=1 のときは素通し。4 のときは softmax して
        ウマ (1.2 / 0.3 / -0.1 / -1.8) の期待値を返す。
        RL 側や診断はスカラーを前提にしているので、その境目をここ 1 箇所に閉じ込める。
        """
        if self.value_classes == 1:
            return v_head
        w = self._placement_pts.to(dtype=v_head.dtype, device=v_head.device)
        return (F.softmax(v_head.float(), dim=-1).to(v_head.dtype) * w).sum(-1, keepdim=True)


class SuitSymResBlock(nn.Module):
    """数牌 3 花色共有の 1D 畳み込み + 字牌 1x1 + 大域プーリング + FiLM 変調ブロック。"""

    def __init__(self, channels: int, cond_dim: int, res_scale: float = 0.2):
        super().__init__()
        self.conv_suit = nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_hon = nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv_pw = nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.global_proj = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.film_gen = nn.Linear(cond_dim, channels * 2)
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor, cond_inv: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.size()
        suits = self.conv_suit(x[:, :, :, :27].view(B, C, 3, 9)).view(B, C, 1, 27)
        hon = self.conv_hon(x[:, :, :, 27:])
        h = F.relu(self.bn1(torch.cat([suits, hon], dim=-1)))
        out = self.bn2(self.conv_pw(h))
        g = torch.cat([out.mean(dim=-1, keepdim=True), out.amax(dim=-1, keepdim=True)], dim=1)
        out = out + self.global_proj(g)
        gamma, beta = self.film_gen(cond_inv).view(B, C * 2, 1, 1).chunk(2, dim=1)
        out = (1.0 + gamma) * out + beta
        return F.relu(out * self.res_scale + x)


class MahjongTileNetV2(nn.Module):
    """花色対称 1D 幹 + 34 牌逐牌 Cross-Attention による近代麻雀ネットワーク (v2_modern)。"""

    def __init__(self, input_channels=130, cond_dim=66, seq_vocab=991, num_blocks=12,
                 channels=256, value_classes=4, dealin_head=True, outcome_head=True,
                 seq_len=128, seq_masked=True, dropout_p=0.0, arch_kind: str = "v2_modern"):
        super().__init__()
        self.input_channels = input_channels
        self.cond_dim = cond_dim
        self.seq_vocab = seq_vocab
        self.value_classes = value_classes
        self.has_dealin_head = dealin_head
        self.has_outcome_head = outcome_head
        self.channels = channels
        self.register_buffer("_placement_pts", torch.tensor(PLACEMENT_POINTS, dtype=torch.float32), persistent=False)

        self.stem_suit = nn.Conv2d(input_channels, channels, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.stem_hon = nn.Conv2d(input_channels, channels, kernel_size=(1, 1), bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        self.suit_cond_proj = nn.Linear(3, channels)
        self.res_blocks = nn.ModuleList(
            [SuitSymResBlock(channels, cond_dim, res_scale=0.2) for _ in range(num_blocks)]
        )

        # 花色不変な牌位置埋め込み (数牌 1..9 は 3 色で共有、字牌 7 種は固有)
        self.rank_emb = nn.Parameter(torch.zeros(9, channels))
        self.honor_emb = nn.Parameter(torch.zeros(7, channels))
        self.global_queries = nn.Parameter(torch.zeros(1, 2, channels))

        self.seq_encoder = DiscardSequenceEncoder(
            vocab_size=seq_vocab, embed_dim=channels, num_heads=8, num_layers=4,
            max_len=seq_len, seq_dropout_p=0.0, seq_masked=True, suit_equiv=True,
        )

        # 36 クエリ (34 牌 + 2 大域) が事件列を直接参照する Cross-Attention
        self.num_heads = 8
        self.head_dim = channels // 8
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.ca_out = nn.Linear(channels, channels)
        self.ca_same_suit_bias = nn.Parameter(torch.zeros(8, 1, 1))
        self.ca_norm1 = nn.LayerNorm(channels)
        self.ca_ffn1 = nn.Linear(channels, channels * 4)
        self.ca_ffn2 = nn.Linear(channels * 4, channels)
        self.ca_norm2 = nn.LayerNorm(channels)

        q_suit = [0] * 9 + [1] * 9 + [2] * 9 + [-1] * 9  # 27..33 字牌と 34..35 大域は -1
        self.register_buffer("_q_suit", torch.tensor(q_suit, dtype=torch.long), persistent=False)

        self.cond_proj = nn.Linear(cond_dim, channels)
        self.fusion_fc = nn.Sequential(
            nn.Linear(channels * 5, 512), nn.LayerNorm(512), nn.ReLU(inplace=True),
        )
        self.tile_ctx = nn.Linear(512, 128)

        def build_tile_head(out_ch: int):
            return nn.Sequential(
                nn.Conv2d(channels + 128, 128, 1), nn.ReLU(inplace=True),
                nn.Conv2d(128, out_ch, 1),
            )

        self.policy_tile = build_tile_head(2)
        self.policy_other = nn.Linear(512, 17)
        self.aux_danger = build_tile_head(3)
        self.aux_waits = build_tile_head(3)
        if dealin_head:
            self.aux_dealin = build_tile_head(3)
        self.value_head = nn.Linear(512, value_classes)
        self.aux_tenpai = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Linear(256, 3))
        if outcome_head:
            self.aux_outcome = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Linear(256, 4))

    def _split_cond(self, cond_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """cond_vec (B, 66) を花色不変成分 (B, 66) と花色別成分 (B, 3, 3) に分ける。"""
        if self.cond_dim != 66:
            return cond_vec, cond_vec.new_zeros((cond_vec.size(0), 3, 3))
        o1 = cond_vec[:, 33:36]
        o2 = cond_vec[:, 42:45]
        o3 = cond_vec[:, 51:54]
        per_suit = torch.stack([o1, o2, o3], dim=-1)  # (B, 3 suits, 3 opps)
        cond_inv = cond_vec.clone()
        for off, block in ((33, o1), (42, o2), (51, o3)):
            s_vals, _ = torch.sort(block, dim=-1)
            cond_inv[:, off:off + 3] = s_vals
        return cond_inv, per_suit

    def forward(self, state_2d, cond_vec, seq_hist, rl_mode=False, want_dealin=False):
        B = state_2d.size(0)
        x = state_2d.reshape(B, self.input_channels, 36)[:, :, :34].unsqueeze(2)
        cond_inv, per_suit = self._split_cond(cond_vec)

        suits = self.stem_suit(x[:, :, :, :27].view(B, self.input_channels, 3, 9)).view(B, self.channels, 1, 27)
        suit_bias = self.suit_cond_proj(per_suit)  # (B, 3, C)
        suits = suits + suit_bias.transpose(1, 2).unsqueeze(2).repeat_interleave(9, dim=-1)
        hon = self.stem_hon(x[:, :, :, 27:])
        out = F.relu(self.stem_bn(torch.cat([suits, hon], dim=-1)))
        for block in self.res_blocks:
            out = block(out, cond_inv)

        tile_pos = torch.cat([self.rank_emb.repeat(3, 1), self.honor_emb], dim=0).unsqueeze(0)  # (1, 34, C)
        tile_q = out.squeeze(2).transpose(1, 2) + tile_pos  # (B, 34, C)
        cond_emb = self.cond_proj(cond_inv)
        glob_q = self.global_queries.expand(B, -1, -1) + cond_emb.unsqueeze(1)
        queries = torch.cat([tile_q, glob_q], dim=1)  # (B, 36, C)

        seq_kv = self.seq_encoder(seq_hist)
        T = seq_hist.size(1)
        non_pad = seq_hist != (self.seq_vocab - 1)
        first_ok = non_pad[:, :1] | (~non_pad.any(dim=1, keepdim=True))
        safe = torch.cat([first_ok, non_pad[:, 1:]], dim=1)
        key_mask_f = safe.to(queries.dtype).unsqueeze(1).unsqueeze(1)  # (B, 1, 1, T)

        q = self.q_proj(queries).view(B, 36, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(seq_kv).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(seq_kv).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        sx = F.embedding(seq_hist, self.seq_encoder.token_suit.unsqueeze(-1)).squeeze(-1)  # (B, T)
        same_suit = ((self._q_suit.view(1, 36, 1) == sx.unsqueeze(1)) & (sx.unsqueeze(1) >= 0)).to(
            queries.dtype
        ).unsqueeze(1)
        scores = scores + same_suit * self.ca_same_suit_bias.unsqueeze(0) + (1.0 - key_mask_f) * -1e9
        attn_w = F.softmax(scores, dim=-1)
        ca = self.ca_out(torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B, 36, self.channels))
        fused = self.ca_norm1(queries + ca)
        fused = self.ca_norm2(fused + self.ca_ffn2(F.relu(self.ca_ffn1(fused))))

        tile_tok = fused[:, :34, :]  # (B, 34, C)
        glob_tok = fused[:, 34:, :].reshape(B, self.channels * 2)
        global_h = self.fusion_fc(torch.cat([
            glob_tok, tile_tok.mean(dim=1), tile_tok.amax(dim=1), cond_emb,
        ], dim=-1))

        g_tile = self.tile_ctx(global_h).unsqueeze(-1).expand(-1, -1, 34)
        feat = torch.cat([tile_tok.transpose(1, 2), g_tile], dim=1).unsqueeze(2)  # (B, C+128, 1, 34)
        pt = self.policy_tile(feat).squeeze(2)  # (B, 2, 34)
        p_out = torch.cat([pt[:, 0, :], pt[:, 1, list(RED5_TILE_IDS)], self.policy_other(global_h)], dim=1).to(torch.float32)

        global_aux = global_h.detach() if rl_mode else global_h
        if rl_mode:
            g_aux = self.tile_ctx(global_aux).unsqueeze(-1).expand(-1, -1, 34)
            feat_aux = torch.cat([tile_tok.detach().transpose(1, 2), g_aux], dim=1).unsqueeze(2)
        else:
            feat_aux = feat
        take34 = lambda z: z.squeeze(2).reshape(B, 102).to(torch.float32)

        v_head = self.value_head(global_h).to(torch.float32)
        aux_t = self.aux_tenpai(global_aux).to(torch.float32)
        aux_d = take34(self.aux_danger(feat_aux))
        aux_w = take34(self.aux_waits(feat_aux))
        if want_dealin:
            extra = [take34(self.aux_dealin(feat_aux))] if self.has_dealin_head else []
            if self.has_outcome_head:
                extra.append(self.aux_outcome(global_aux).to(torch.float32))
            return (p_out, v_head, aux_t, aux_d, aux_w, *extra)
        return p_out, v_head, aux_t, aux_d, aux_w

    def expected_placement(self, v_head: torch.Tensor) -> torch.Tensor:
        if self.value_classes == 1:
            return v_head
        w = self._placement_pts.to(dtype=v_head.dtype, device=v_head.device)
        return (F.softmax(v_head.float(), dim=-1).to(v_head.dtype) * w).sum(-1, keepdim=True)


class DirectMLSafeAdamW(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                state["step"] += 1
                step = state["step"]

                p.mul_(1 - group["lr"] * group["weight_decay"])
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).add_(grad * grad, alpha=1 - beta2)

                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                step_size = group["lr"] / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def directml_safe_bce_with_logits(logits, targets):
    probs = torch.sigmoid(logits)
    probs = torch.clamp(probs, 1e-7, 1.0 - 1e-7)
    return -(targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs)).mean()


def masked_log_probs(logits, mask, neg_inf=-1e9):
    """合法手マスクを適用した log-softmax。サンプリング側と更新側で必ずこれを使う。"""
    masked = logits + (1.0 - mask) * neg_inf
    return torch.log(F.softmax(masked, dim=-1) + 1e-8), masked


def directml_safe_masked_sample(logits, mask, generator=None):
    """
    合法手マスク付きのカテゴリカル・サンプリング (Gumbel-max 法)。

    【重大な修正】torch.distributions.Categorical は DirectML バックエンドでは
    多項サンプリングが正しく動かず、**マスクで禁止したアクションを返す**ことがある。
    実測では返された行動の log_prob が log(1e-7) ≈ -15.94 に張り付き、
    PPO の重要度比が第0エポックから exp(5) のクリップ上限 (≈148) に飽和していた。
    つまりロールアウトの行動は「方策からのサンプル」になっていなかった。

    Gumbel-max は elementwise 演算と argmax だけで構成されるため DirectML でも安全。
    マスクされた要素は -1e9 のままなので選ばれることはない。

    Returns:
        (actions, log_probs) — log_probs は更新側とまったく同じ式で計算した値
    """
    log_probs, _ = masked_log_probs(logits, mask)
    # 乱数は CPU で作って転送する (デバイス側 RNG の実装差を避けるため)
    uniform = torch.rand(log_probs.shape, generator=generator, device="cpu")
    uniform = uniform.clamp_(1e-20, 1.0).to(log_probs.device)
    gumbel = -torch.log(-torch.log(uniform))
    actions = torch.argmax(log_probs + gumbel, dim=-1)
    chosen = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    return actions, chosen


def directml_safe_weighted_bce(logits, targets, pos_weight=1.0):
    """
    pos_weight つき BCE。

    F.binary_cross_entropy_with_logits は DirectML では aten::log_sigmoid_forward が
    未対応で CPU にフォールバックし、学習速度を大きく落とす。
    log(sigmoid) を明示的に組み立てて GPU 上に留める。
    """
    probs = torch.clamp(torch.sigmoid(logits), 1e-7, 1.0 - 1e-7)
    loss = -(pos_weight * targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs))
    return loss.mean()


def directml_safe_stable_bce(logits, targets, pos_weight: float = 1.0, mask: torch.Tensor | None = None):
    """clamp に依らない DirectML 安全な数値安定 BCE (|logit|>16 でも勾配が死なない)。"""
    x = logits.float()
    y = targets.float()
    bce = F.relu(x) - x * y + torch.log1p(torch.exp(-x.abs()))
    if pos_weight != 1.0:
        bce = bce * (1.0 + (pos_weight - 1.0) * y)
    if mask is not None:
        m = mask.float()
        return (bce * m).sum() / m.sum().clamp_min(1.0)
    return bce.mean()


def directml_safe_huber(pred, target, beta: float = 1.0, reduction: str = "mean",
                        mask: torch.Tensor | None = None):
    """
    Huber (SmoothL1) 損失を基本演算だけで組み立てたもの。

    【重大】nn.SmoothL1Loss / F.smooth_l1_loss を DirectML で使ってはいけない。
    この損失を **和に加えるだけで、係数が 0.0 であっても** 同じ計算グラフ内の
    他の全ての勾配が壊れる。実測 (39M パラメータ、バッチ 256):

        loss = policy                            -> |grad| = 8.660
        loss = policy + 0.0 * SmoothL1Loss(...)  -> |grad| = 0.0013   (1/6600)
        loss = policy + 0.0 * この関数            -> |grad| = 8.851   (正常)
        loss = policy + 0.0 * MSE                -> |grad| = 8.702   (正常)

    前向きの損失値は正しいまま勾配だけが潰れるため、極めて発見しにくい。
    Adam は勾配の大きさに不変なので、潰れた勾配でも学習率どおりに更新を続け、
    モデルはパラメータ空間をランダムウォークして損失が単調増加する。

    beta は nn.SmoothL1Loss と同じ意味 (|d| < beta で二次、それ以外で線形)。
    """
    diff = pred - target
    abs_diff = diff.abs()
    loss = torch.where(abs_diff < beta, 0.5 * diff * diff / beta, abs_diff - 0.5 * beta)
    if mask is not None:
        w = mask.to(loss.dtype)
        return (loss * w).sum() / w.sum().clamp(min=1e-6)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()
