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
        self.film_gen = nn.Linear(cond_dim, channels * 2)
        self.res_scale = res_scale

    def forward(self, x, cond):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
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

    def forward(self, src):
        B, T, C = src.size()
        qkv = self.qkv(src)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = self.dropout1(F.softmax(scores, dim=-1))
        attn_out = self.out_proj(torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(B, T, C))
        src = self.norm1(src + self.dropout2(attn_out))
        ff_out = self.linear2(self.dropout(F.relu(self.linear1(src))))
        return self.norm2(src + self.dropout(ff_out))


class DiscardSequenceEncoder(nn.Module):
    def __init__(self, vocab_size=273, embed_dim=256, num_heads=8, num_layers=4, max_len=100):
        super().__init__()
        # 【特徴量 v2 2026-09-16】填充符は語彙の最後 (v1: 273-1=272 / v2: 991-1=990)、
        # 位置埋め込みの長さは引数。既定値では従来と 1 ビットも変わらない
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=vocab_size - 1)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        self.layers = nn.ModuleList(
            [DirectMLSafeTransformerLayer(embed_dim, num_heads, embed_dim * 4, dropout=0.1) for _ in range(num_layers)]
        )

    def forward(self, x):
        seq_len = x.size(1)
        out = self.embedding(x) + self.pos_embedding[:, :seq_len, :]
        for layer in self.layers:
            out = layer(out)
        return out


class MahjongBeliefCrossAttention(nn.Module):
    def __init__(self, cnn_dim=1024, seq_dim=256, num_heads=8, dropout_p=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cnn_dim, kdim=seq_dim, vdim=seq_dim, num_heads=num_heads, dropout=dropout_p, batch_first=True
        )
        self.norm = nn.LayerNorm(cnn_dim)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, cnn_query, seq_kv):
        q = cnn_query.unsqueeze(1)
        attn_out, _ = self.cross_attn(q, seq_kv, seq_kv)
        return self.norm(cnn_query + self.dropout(attn_out.squeeze(1)))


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
    """重みの形から構成を **入力の形まで含めて** 読み取る (人が旗で渡すと取り違える)。

    返り値はそのまま SmartMahjongMultiTaskNet(**cfg) に渡せる。
    """
    blocks = {int(k.split(".")[1]) for k in sd if k.startswith("res_blocks.")}
    return dict(
        input_channels=int(sd["conv_init.weight"].shape[1]),
        cond_dim=int(sd["res_blocks.0.film_gen.weight"].shape[1]),
        seq_vocab=int(sd["seq_encoder.embedding.weight"].shape[0]),
        seq_len=int(sd["seq_encoder.pos_embedding"].shape[1]),
        num_blocks=len(blocks),
        value_classes=int(sd["value_head.weight"].shape[0]),
        spatial_heads=any(k.startswith("tile_ctx.") for k in sd),
        dealin_head=any(k.startswith("aux_dealin.") for k in sd),
        outcome_head=any(k.startswith("aux_outcome.") for k in sd),
    )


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
                 outcome_head=False, seq_len=100):
        super().__init__()
        self.value_classes = value_classes
        self.spatial_heads = spatial_heads
        self.conv_init = nn.Conv2d(input_channels, 256, kernel_size=3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(256)
        self.res_blocks = nn.ModuleList(
            [FiLMResBlock2D(256, cond_dim, dropout_p, res_scale=0.1) for _ in range(num_blocks)]
        )

        self.cnn_proj = nn.Sequential(nn.Linear(256 * 4 * 9, 1024), nn.LayerNorm(1024), nn.ReLU(inplace=True))
        self.seq_encoder = DiscardSequenceEncoder(vocab_size=seq_vocab, embed_dim=256, num_heads=8, num_layers=4,
                                                  max_len=seq_len)
        self.cross_attention = MahjongBeliefCrossAttention(cnn_dim=1024, seq_dim=256, num_heads=8, dropout_p=dropout_p)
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
                extra = [self.aux_dealin(hidden_aux).to(torch.float32)]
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
        out_aux = out.detach() if rl_mode else out
        g_aux = self.tile_ctx(hidden_aux)[:, :, None, None].expand(-1, -1, 4, 9)
        feat_aux = torch.cat([out_aux, g_aux], dim=1)
        take34 = lambda z: z.reshape(b, 3, 36)[:, :, :34].reshape(b, 102).to(torch.float32)
        aux_d = take34(self.aux_danger(feat_aux))
        aux_w = take34(self.aux_waits(feat_aux))
        if want_dealin:
            extra = [take34(self.aux_dealin(feat_aux))]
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
        w = torch.tensor(PLACEMENT_POINTS, dtype=v_head.dtype, device=v_head.device)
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


def directml_safe_huber(pred, target, beta: float = 1.0, reduction: str = "mean"):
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
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()
