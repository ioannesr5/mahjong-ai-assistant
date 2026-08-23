# 再構築後の使い方 (Rebuild guide)

`修正方案.md` の 阶段0〜阶段5 に沿ってコードを再構築した後の手順。
**アーキテクチャ (256x4x9 入力 / 18 FiLM-ResBlock / 4 層 Transformer / Cross-Attention /
54 次元 policy + value + 3 aux) は一切変更していない。**

---

## 0. 現在の状態

| 項目 | 状態 |
|---|---|
| コード | 阶段0〜阶段5 適用済み。**旧モデル向けの足場コードは撤去済み** |
| テスト | `pytest` 68 件すべて green |
| データセット | **未構築**（`data/*.h5` は旧形式・ラベル破損。捨ててよい） |
| SL モデル | **未学習**（`smart_mahjong_base_policy_v2.pth` は旧データ由来。捨ててよい） |
| RL | SL 学習後に開始する |

### 撤去した足場コード

ゼロから学習し直す前提なので、壊れたチェックポイントを延命するための仕組みは削除した:

| 削除したもの | 理由 |
|---|---|
| `repair_policy_head()` / `MJ_REPAIR_HEAD` / `MJ_CALL_PENALTY` | 死んだ出力行を再初期化して和了できるようにする応急処置。正しいデータで学習すれば不要。**残しておくと、まれにしか出ない KYUSHUKYUHAI などの正当に小さい行を誤って再初期化する危険がある** |
| `adapt_policy_state_dict()` / `actions.Legacy47` | 旧 47 次元 (pymahjong v1.0) からの移行。旧重みは壊れたデータ由来なので移行せず、**明示的なエラーで拒否**する |

`diagnose_policy_head()` は**診断として残してある**。起動時に未学習の行があれば警告する。

---

## 1. ファイル構成

| ファイル | 役割 |
|---|---|
| `actions.py` | 54 次元アクション空間の**唯一の真源**。pymahjong の定数を import して起動時に検証 |
| `feature_extractor.py` | 256 チャネル特徴抽出器。**SL と RL が共有する唯一の実装** |
| `state_codec.py` | 状態テンソルの保存形式 (36 KB → 7.2 KB、lzf 圧縮後 実測 389 B/サンプル) |
| `mjai_parser.py` | 牌譜 → 学習サンプル (打牌 / 鳴き応答 / 立直宣言 / 和了、正例と負例の両方) |
| `data_builder.py` | HDF5 構築 (対局単位分割・test split・マニフェスト・並列解析) |
| `models.py` | ネットワーク定義の**唯一の定義場所** + DirectML 安全なサンプラ |
| `supervised_trainer.py` | 教師あり学習 (合法手マスク・決定タイプ別指標・凍結ベースライン保存) |
| `mahjong_env.py` | 自己対局環境 (公開情報を観測と突き合わせて追跡、半荘連続) |
| `placement_model.py` | **終局順位予測器 (GRP)**。点棒状況 -> 最終順位分布。方策とは独立した小さなネットワーク |
| `reward.py` | 報酬関数と成分分解 (既定は GRP による順位点差分) |
| `rl_ppo_trainer.py` | PPO + KL 錨定 + SIL + フェーズ課程 |
| `probe_policy_behavior.py` | 行動プローブ (和了率・鳴き率の実測) |
| `benchmark_agreement.py` | **鳳凰卓プレイヤーとの一致率ベンチマーク**。対戦相手不要の絶対指標 |
| `run_pipeline.py` | **全ステージの自動実行**。ゲート付き、断点続行の自動検出つき |

---

## 2. 実行順序 (ゼロから)

### 自動パイプライン (推奨)

```bash
.venv/Scripts/python.exe run_pipeline.py
```

これ 1 本で「データ構築 -> 順位予測器 -> 教師あり学習 -> 一致率ベンチマーク -> 行動プローブ」
を通しで実行する。特徴は 2 つ:

**1. 各ステージの間にゲート (受け入れ判定) がある**

このプロジェクトが壊れていた原因はどれも「気付かないまま次へ進めた」ことだった。
ゲートに引っかかるとそこで止まり、何をどう直すかを表示する。

| ゲート | 検出するもの | 過去の事故 |
|---|---|---|
| データ | 字牌の打牌比率 >15%、最頻牌 <12% | 字牌が全て 1m に潰れ、1m が打牌の 36.5% を占めていた |
| データ | RIICHI/RON/TSUMO/PASS が 1 件以上 | これらが 0 件で、出力行が未学習のまま死んでいた |
| データ | 局収支・終局順位点の分散 > 0 | target_score が全部ゼロだった |
| GRP | 順位的中率 >0.35、オーラスのトップ目とラス目が分離 | — |
| SL | 打牌 top-1 >0.55、宣言系の出力行が生きている | 立直/ロン/ツモの行が死んでいた |
| 一致率 | 人間との鳴き率・立直率の乖離 <2 倍 | 鳴ける場面で必ず鳴いていた |
| プローブ | 和了実行率 >95%、鳴き命中率 10~55% | 和了できる場面でパスしていた |

**2. どこまで終わったかを自動検出して続きから再開する**

「ファイルがあるか」ではなく「そのステージが最後まで終わったか」を見る。
たとえば data_builder は train -> val -> test の順に書くので、
Ctrl+C で止めると train は存在するが中身は不完全 —— この状態を正しく「未完了」と判定する
(HDF5 の `report` 属性は close() のときだけ書かれるので、これを完了の signal に使っている)。

上流をやり直した場合は、下流が古くなったことも検出して作り直す。

```bash
python run_pipeline.py --status       # 何も実行せず状態だけ表示
python run_pipeline.py                # 続きから自動で再開
python run_pipeline.py --only sl      # 1 ステージだけ
python run_pipeline.py --force        # 完了済みでもやり直す
python run_pipeline.py --with-ppo     # PPO まで通しで (PPO は終了条件が無いので既定では起動しない)
```

規模やハードウェアの指定は §4 の値が既定になっている。変えたいときは:

```bash
python run_pipeline.py --max-files 40000 --data-workers 14 --batch-size 512 --epochs 20
```

以下は各ステージを手動で実行する場合の手順。

### ⓪ 旧モデルを退避する

`rl_ppo_trainer.py` は起動時に `smart_mahjong_ppo_*.pth` を探して自動再開する。
壊れた重みを拾わないよう、先に退避するか `MJ_FRESH_START=1` を使う。

```bash
mkdir -p archive_broken && mv smart_mahjong_*.pth archive_broken/
```

### ① テストを通す

```bash
.venv/Scripts/python.exe -m pytest -q
```

### ② データセットを構築する

```bash
.venv/Scripts/python.exe data_builder.py --out data_v3 --workers 12 --max-files 40000
```

実測にもとづく規模感 (400 対局から外挿):

| 対局数 | サンプル数 | 圧縮後サイズ | SL 1 epoch |
|---|---|---|---|
| 10,000 | 約 640 万 | 約 2.5 GB | 約 1.7 時間 |
| 40,000 | 約 2,600 万 | 約 10 GB | 約 7 時間 |
| 184,425 (全件) | 約 1.2 億 | 約 46 GB | 約 32 時間 |

構築後のアクション分布に `RIICHI` / `RON` / `TSUMO` / `PASS_RESPONSE` /
`PASS_RIICHI` が並んでいることを必ず確認する。

### ②' 終局順位予測器 (GRP) を学習する

```bash
.venv/Scripts/python.exe placement_model.py --max-files 30000
```

数分で終わる (実測: 4000 対局・6 epoch で約 5 秒)。`placement_model.pth` が出力される。

これは**報酬の定義そのもの**を変える。局収支ではなく
「期待順位点の変化 EV(局後) - EV(局前)」を各局の報酬にするため、
オーラスの着順打法が初めて学習可能になる。健全性の目安:

```
東1局・全員 25000 点での期待順位点: [-0.065, -0.100, -0.088, -0.111]   <- ウマの平均 -0.1 付近
オーラス 5万点トップ: +1.177   オーラス 1.6万点ラス: -0.782
```

### ③ SL を学習する

```bash
.venv/Scripts/python.exe supervised_trainer.py --data data_v3
```

**エポック数は指定しない。** `--max-samples` (既定 2.5 億) から自動計算される。

理由: 牌譜 18 万局を全部使うとデータセットは **1 億サンプル** になる。
実測スループット 927 サンプル/秒 では

| 設定 | 総サンプル | 所要 |
|---|---|---|
| 20 エポック (旧既定) | 21 億 | **26 日** |
| 予算 2.5 億 -> 自動で 2 エポック | 2.1 億 | **2.6 日** |

39M パラメータのモデルに 21 億サンプルは過剰であり、
「エポック数」を固定値で持つこと自体がデータ量に対して壊れやすい。

検証と保存もステップ基準に変えてある:

| 項目 | 旧 | 新 |
|---|---|---|
| 検証の頻度 | 1 エポック = **31.7 時間に 1 回** | 4000 ステップ = **約 37 分に 1 回** |
| 検証に使う件数 | 588 万件 = **39 分/回** | 6 万件 = **24 秒/回** |
| 最良モデルの保存 | 31.7 時間に 1 回 | 約 37 分に 1 回 |

旧設定では途中で落ちると最大 32 時間ぶんが消えていた。

成果物:
* `smart_mahjong_base_policy_v3.pth` — 学習済みモデル
* `sl_baseline_frozen.pth` — **凍結ベースライン。RL の KL 錨点かつ評価基準。上書き禁止**
* `sl_metrics_v3.json` — 決定タイプ別の検証指標

終了時に `policy_out` 各行のノルムが表示される。
`RIICHI` / `RON` / `TSUMO` が `**DEAD**` ならデータかラベルがまだおかしい。

### ④ 行動を実測する

```bash
.venv/Scripts/python.exe probe_policy_behavior.py smart_mahjong_base_policy_v3.pth 6000
```

合格ライン: 和了実行率 > 95% / 鳴き命中率 25〜40% / 立直機会が 0 でないこと。

### ④' 鳳凰卓プレイヤーとの一致率を測る (外部の対戦相手が不要な絶対指標)

```bash
.venv/Scripts/python.exe benchmark_agreement.py --data data_v3 --model sl_baseline_frozen.pth
```

学習にも調整にも一度も使っていない **test スプリット** の各決定点で、
モデルの選択が実際の鳳凰卓プレイヤーとどれだけ一致するかを測る。
自己対局の平均順位が「自分の血統の中での相対値」でしかないのに対し、
これは再現可能な絶対指標で、数分で終わる。

出力:
* 決定タイプ別 (打牌 / 鳴き応答 / 立直宣言) の top-1 / top-3 一致率と NLL
* 局面フェーズ別 (序盤 / 中盤 / 終盤)、オーラス限定
* **行動スタイル比較**: 同じ局面で人間とモデルがどれだけ鳴く / 立直するか

合格ライン:
| 指標 | 目安 |
|---|---|
| 打牌 top-1 | **> 0.60**。0.55 を切るなら特徴かラベルにまだ問題がある |
| 打牌 top-3 | > 0.85 |
| 鳴き応答 top-1 | > 0.80 |
| 鳴き率 (人間 vs モデル) | **2 倍以上ずれていたら PASS 負例が効いていない** |
| 立直率 (人間 vs モデル) | 同上 |

参考: ランダム初期化のモデルで測ると 打牌 top-1 ≈ 0.12、
鳴き率は人間 0.13 に対しモデル 0.91 になる (何でも鳴く)。
学習が効いていればこの差が縮まる。

### ⑤ PPO を回す

```bash
.venv/Scripts/python.exe rl_ppo_trainer.py
```

`sl_baseline_frozen.pth` が無ければ起動時にエラーで止まる (壊れた重みを拾わないため)。

---

## 3. 常時監視すべき指標

| 指標 | 期待値 | 外れたときの意味 |
|---|---|---|
| **`ratio0`** (第0エポックの重要度比) | **1.00 ± 0.02** | サンプリングと更新で方策が食い違っている。**この値が壊れている間、PPO の更新は無意味** |
| `Win` (和了率) | > 15% | 和了アクションが死んでいる |
| 鳴き率 | 25〜40% | PASS 負例が効いていない |
| `[Reward]` の各成分 | payoff が主、shaping は従 | シェーピングが本来の目的を上回っている |
| `[Head Check] 死行` | なし | 未学習の出力行が残っている |
| `[Reward]` の `grp` と補助項の比 | 補助項 (shanten/ukeire) の合計が `grp` の 3 割以下 | シェーピングが本来の目的を上回っている。実測で ukeire が grp の **15 倍** になっていた事故がある |

`ratio0` の警告は、今回発見した
「DirectML の `Categorical` が非合法アクションを返す」級のバグを
唯一検出できる指標なので、**絶対に消さないこと**。

`sl_history.csv` の `grad_norm` も同じ理由で消してはいけない。
健全な値は 1〜10。1e-2 を下回り続けたら backward が壊れている。

### DirectML で使ってはいけない標準 API

いずれも「前向きは正しいのに backward だけ壊れる / 非合法な結果を返す」ため、
症状からは原因にたどり着けない。**必ず代替を使うこと**。

| 使ってはいけない | 代替 | 症状 |
|---|---|---|
| `nn.SmoothL1Loss` / `F.smooth_l1_loss` | `models.directml_safe_huber` | 損失に含めるだけで**同じグラフ内の全勾配が 1/20000 に潰れる**。前向きの損失値は正しい。Adam は勾配の大きさに不変なので学習は進んでいるように見えるが、損失は単調増加する |
| `torch.distributions.Categorical` | `models.directml_safe_masked_sample` | マスクで禁止したアクションを返す。PPO の重要度比が飽和する |
| `F.one_hot` | `arange` との比較 (`target.unsqueeze(1) == classes`) | scatter が未対応でエラー |
| `F.binary_cross_entropy_with_logits` | `models.directml_safe_bce_with_logits` | CPU にフォールバックして大幅に遅くなる |
| `F.cross_entropy(..., label_smoothing=)` | `supervised_trainer.masked_cross_entropy` | 非合法クラスの -1e9 を拾って損失が 1.7e7 に爆発する |

この表は `tests/test_losses.py` の AST 走査で機械的に守られている
(`nn.SmoothL1Loss` を再導入するとテストが落ちる)。

---

## 4. ハードウェア占有量の調整

### この機体の想定値 (Ryzen 9 9950X3D / 32 GB / RX 9070 XT 16 GB)

実測したプロセスあたりのメモリ:

| プロセス | 実測 RSS |
|---|---|
| torch を import しただけ | 180 MB |
| ロールアウト worker (torch + 環境) | **186 MB** |
| 評価 worker (torch + 環境 + モデル 2 個) | **511 MB** |

論理 32 スレッド / 物理 16 コア、実装メモリ 33.4 GB、VRAM 16 GB。
これを踏まえた推奨設定:

| 設定箇所 | 推奨値 | 根拠 |
|---|---|---|
| `data_builder.py --workers` | **14** | 物理 16 コア。解析は純 CPU バウンドなので物理コア数に寄せる。14 × 約 400 MB ≈ 5.6 GB |
| `supervised_trainer.py --batch-size` | **512** | 16 GB VRAM に対し batch 512 で約 2.3 GB。まだ余裕があるので 1024 も試す価値あり |
| `supervised_trainer.py --num-workers` | **8** | DataLoader。SSD なら 8 で頭打ち |
| `supervised_trainer.py --accumulation-steps` | **2** | 実効バッチ 1024。VRAM を増やさず勾配を安定させる |
| `rl_ppo_trainer.py` `NUM_WORKERS` | **24** | 24 × 186 MB ≈ 4.5 GB。評価と同時に走っても余裕がある。32 スレッドあるので CPU 的にはもっと積めるが、メモリと GPU 推論の待ち行列が先に飽和する |
| `rl_ppo_trainer.py` `STEPS_PER_WORKER` | **256** | 24 × 256 = 6144 サンプル/イテレーション。更新時に一括で GPU に載って約 230 MB |
| `mini_batch_size` | **512** | VRAM の主因。16 GB なら 1024 でも入るはず |
| `num_eval_workers` | **12** | 12 × 511 MB ≈ 6.1 GB。ロールアウト 24 本 (4.5 GB) と同時でも 11 GB 程度 |
| `EVAL_HANCHAN` | **500** (日常) / 2500 (里程標) | 500 なら約 25 分。2500 は約 2 時間 |

同時最大メモリの見積り: ロールアウト 4.5 GB + 評価 6.1 GB + 本体 2 GB ≈ **13 GB**。
33 GB に対して十分な余裕がある。CPU も 24 + 12 = 36 プロセスで
32 スレッドをわずかに超える程度 (評価中はロールアウトが GPU 待ちで止まるので実質問題ない)。

**VRAM が余っているのが一番もったいない点**なので、
まず `--batch-size 1024` / `mini_batch_size 1024` を試して、
DirectML が落ちないか・スループットが上がるかを確認するとよい。

### 症状から引く早見表

| 症状 | 触る場所 |
|---|---|
| CPU を他の作業に空けたい | `data_builder --workers` を 8 に、`NUM_WORKERS` を 12 に |
| メモリが足りない | `num_eval_workers` (1 本 511 MB) → `NUM_WORKERS` (1 本 186 MB) の順に削る |
| VRAM が足りない | `mini_batch_size` → `--batch-size` の順に半分にする |
| 評価が長すぎる | `EVAL_HANCHAN` を 500 に。**評価コストの 97% は CPU 上の batch=1 前向き (11.1 ms/回)** |
| SL が長すぎる | `--max-files` を減らす (1 epoch の実測は §2 の表) |
| 学習が遅い割に GPU が暇 | `--batch-size` を上げる。実測 1038 サンプル/秒 (batch 256) で GPU は飽和していない |

### 各パラメータの意味 (機種非依存)

| 指定 | 効果 |
|---|---|
| `data_builder --workers` | 解析プロセス数。CPU 使用率はほぼこれで決まる |
| `data_builder --max-files` | 対局数。ディスクと後段の学習時間を直接決める |
| `data_builder --call-negative-rate` | 鳴き負例の採用率。1.0 未満でサンプル数と時間を削減 |
| `supervised_trainer --batch-size` | VRAM の主因 (活性化がバッチに比例) |
| `supervised_trainer --accumulation-steps` | VRAM を増やさず実効バッチを増やす |
| `supervised_trainer --final-value-weight` | 価値目標に占める終局順位点の割合 (0=局収支のみ / 1=順位点のみ) |
| `NUM_WORKERS` | 自己対局プロセス数。CPU と RAM の主因 |
| `STEPS_PER_WORKER` | `NUM_WORKERS × STEPS_PER_WORKER` = 1 イテレーションの経験数。更新時に一括で GPU に載る |
| `mini_batch_size` | PPO 更新時の VRAM の主因 |
| `trainer.ppo_epochs` | 1 バッチを何周するか = 更新時間に比例 |
| `EVAL_INTERVAL` / `EVAL_HANCHAN` / `num_eval_workers` | 評価の頻度・精度・並列度 |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | worker 内の BLAS スレッド数。既に 1 固定 (変更不要) |

## 5. 環境変数

| 変数 | 既定 | 意味 |
|---|---|---|
| `MJ_FRESH_START` | `0` | `1` で過去の PPO チェックポイントを無視し、SL ベースラインから開始する |

---

## 6. まだ手を付けていない項目

`修正方案.md` の以下は未着手:

* **評価の 4 家バッチ推論** — 実測で評価コストの 97% がここ。他の何よりも先に効く
* 対戦相手プール (固定 SL / 歴代最強 RL / heuristic bot)
* 外部 AI との直接対局。akochan は mjai プロトコル対応だが、
  `mjai_client.cpp` は Boost.ASIO の **TCP クライアント** であり、
  かつ pymahjong -> mjai の橋渡しは原理的に不可能
  (`_proceed()` が単一選択肢の手番を自動実行するため、完全なイベント列を再構成できない)。
  やるなら mjai 側をエンジンにして、こちらが mjai クライアントになる向きで実装すること
* bootstrap 信頼区間 (実装は容易。ただし現行しきい値が誤差以下であることが露呈する)
* 複数 seed での学習と分散報告
* 報酬 ablation マトリクス (A: 素点のみ 〜 F: フル)
* `config/training.yaml` への設定外出し (現在は `rl_ppo_trainer.py` 冒頭の定数)
* 阶段6 の信念モデル (Opponent Belief Model) — 「アーキテクチャ不変」の制約下では
  補助ヘッド以上のことはできない
