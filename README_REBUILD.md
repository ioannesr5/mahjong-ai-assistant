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
| `reward.py` | 報酬関数と成分分解 |
| `rl_ppo_trainer.py` | PPO + KL 錨定 + SIL + フェーズ課程 |
| `probe_policy_behavior.py` | 行動プローブ (和了率・鳴き率の実測) |

---

## 2. 実行順序 (ゼロから)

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

### ③ SL を学習する

```bash
.venv/Scripts/python.exe supervised_trainer.py --data data_v3 --epochs 20
```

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

`ratio0` の警告は、今回発見した
「DirectML の `Categorical` が非合法アクションを返す」級のバグを
唯一検出できる指標なので、**絶対に消さないこと**。

---

## 4. ハードウェア占有量の調整

CPU / RAM / VRAM のどれが詰まっているかで触る場所が違う。実測値つきで示す
(測定環境: 32 論理コア / DirectML GPU)。

### データ構築 (`data_builder.py`) — CPU バウンド

| 指定 | 効果 | 目安 |
|---|---|---|
| `--workers N` | 解析プロセス数。**CPU 使用率はほぼこれで決まる** | 既定 = 論理コア数 − 2。他の作業をするなら 4〜8 に落とす |
| `--max-files N` | 対局数 = ディスクと後段の学習時間を直接決める | 上の表を参照 |
| `--call-negative-rate` | 鳴き負例の採用率。1.0 未満でサンプル数と時間を削減 | 0.5 でサンプル約 −25% |
| `--compression lzf/gzip/none` | `gzip` は約 2 割小さいが構築が数倍遅い | `lzf` 推奨 |

RAM は 1 プロセスあたり数百 MB 程度。`--workers` を上げすぎたときはここが先に詰まる。

### SL 学習 (`supervised_trainer.py`) — GPU バウンド

| 指定 | 効果 | 目安 |
|---|---|---|
| `--batch-size` | **VRAM の主因**。活性化がバッチに比例する | 既定 256。VRAM が足りなければ 128 / 64 |
| `--accumulation-steps` | VRAM を増やさずに実効バッチを増やす | 実効バッチ = batch_size × accumulation_steps |
| `--num-workers` | DataLoader のプロセス数 = CPU と RAM | 既定 6。HDD なら増やす価値あり、SSD なら 4〜6 で十分 |
| `--epochs` | 総時間に直結 | 1 epoch の実測は上の表 |
| `--final-value-weight` | 価値目標に占める終局順位点の割合 (0=局収支のみ / 1=順位点のみ) | 既定 0.5 |

実測スループット: **1038 サンプル/秒 (batch=256、247 ms/step)**。
`batch-size` を半分にしても総スループットはあまり変わらない (GPU が飽和していない)。

### PPO (`rl_ppo_trainer.py`) — CPU と GPU の両方

冒頭の定数を編集する:

| 定数 | 効果 | 目安 |
|---|---|---|
| `NUM_WORKERS` | 自己対局プロセス数。**CPU 使用率と RAM の主因** | 既定 30。CPU を空けたいならここを下げる。1 プロセスあたり約 200 MB |
| `STEPS_PER_WORKER` | `NUM_WORKERS × STEPS_PER_WORKER` = 1 イテレーションの経験数。更新時に**全部まとめて GPU に載る** (7680 サンプルで約 280 MB) | 既定 256 |
| `mini_batch_size` (更新呼び出しの引数) | **VRAM の主因** | 既定 512。足りなければ 256 / 128 |
| `trainer.ppo_epochs` | 1 バッチを何周するか = 更新時間に比例 | 既定 4 |
| `EVAL_INTERVAL` | 評価の頻度 | 既定 500 |
| `EVAL_HANCHAN` | 1 回の評価の半荘数。**評価時間に線形** | 既定 2500 ≈ 2.4 時間 |
| `num_eval_workers` | 評価プロセス数。1 プロセスが CPU 上に 2 モデル (約 310 MB) を持つ | 既定 10 ≈ 3.1 GB RAM |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | worker 内の BLAS スレッド数。既に 1 に固定済み | 変更不要 |

**評価が重いと感じたら最初に触るのは `EVAL_HANCHAN`。**
日常監視は 300〜500 半荘 (約 20〜30 分) で十分で、
里程標のときだけ 2500 に戻すのが実用的。

### いま分かっているボトルネック

| 症状 | 原因 | 効く対策 |
|---|---|---|
| 評価が数時間かかる | 評価ワーカが 1 サンプルずつ CPU 前向き (**11.1 ms/回、評価コストの 97%**)。環境自体は 0.32 ms/step しかかかっていない | 4 家分の推論を 1 バッチにまとめる (未実装、3〜4 倍speedup 見込み) |
| SL が数日かかる | 18 ブロックの ResNet の前向き+逆伝播 | `--max-files` を減らす / epoch を減らす |
| 平均順位の差が判定できない | n=2500 で SE≈0.022、95% CI ±0.044。**しきい値 2.40 と 2.45 の差 0.05 は誤差以下** | しきい値を 0.1 以上に緩めるか、n を 7600 以上に増やす |

---

## 5. 環境変数

| 変数 | 既定 | 意味 |
|---|---|---|
| `MJ_FRESH_START` | `0` | `1` で過去の PPO チェックポイントを無視し、SL ベースラインから開始する |

---

## 6. まだ手を付けていない項目

`修正方案.md` の以下は未着手:

* **評価の 4 家バッチ推論** — 実測で評価コストの 97% がここ。他の何よりも先に効く
* 対戦相手プール (固定 SL / 歴代最強 RL / heuristic / pymahjong 付属の学習済みモデル)
* bootstrap 信頼区間 (実装は容易。ただし現行しきい値が誤差以下であることが露呈する)
* 複数 seed での学習と分散報告
* 報酬 ablation マトリクス (A: 素点のみ 〜 F: フル)
* `config/training.yaml` への設定外出し (現在は `rl_ppo_trainer.py` 冒頭の定数)
* 阶段6 の信念モデル (Opponent Belief Model) — 「アーキテクチャ不変」の制約下では
  補助ヘッド以上のことはできない
