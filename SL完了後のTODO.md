# SL が終わったら、この順に

SL 実行中は `supervised_trainer.py` を触れない (クラッシュ再起動が
ディスク上のコードを読むため)。溜まった修正をここに置いておく。

判定: `step 413,054` 到達、または `stall` が 40 に達して早期終了。
どちらでも `*** ` で始まる行がログに出る。

---

## 1. 【最優先】再開失敗が黙って最初からやり直しになるのを止める

`supervised_trainer.py:621-624` 現状:

```python
except Exception as exc:
    print(f" -> [Warn] 再開に失敗しました ({type(exc).__name__})。最初から学習します")
    step, start_epoch = 0, 0
```

`best_val` は :524 で `inf` に初期化され、これを代入する行は `try` の中にある。
つまり `torch.load` が失敗すると `best_val` は `inf` のまま step=0 で走り出し、
**最初の検証 (乱数に近い重み、val≈3.5) が `3.5 < inf` で「改善」と判定され、
`smart_mahjong_base_policy_v3.pth` と `sl_baseline_frozen.pth` を上書きする**。
見張り番からは正常に見える (プロセスは生きていてチェックポイントも更新される)。

直し方 — 黙って続けるのが害なので、止める:

```python
except Exception as exc:
    print(f" -> [Fatal] 再開に失敗しました ({type(exc).__name__}: {exc})")
    print("    読めないまま最初から走ると、最良重みを乱数で上書きしてしまう。")
    print("    チェックポイントを調べるか、バックアップから戻すこと。")
    raise
```

## 2. `atomic_save` が置き換えに失敗すると学習ごと落ちる

Windows の `os.replace` は、対象ファイルを他プロセスが開いていると
`PermissionError` を投げる。2026-08-25 13:48 に実際に落ちた
(そのときハンドルを握っていたのは、検証のために `cp` した自分)。

`supervised_trainer.py:83-85` を:

```python
def atomic_save(obj, path: str, retries: int = 5, delay: float = 2.0) -> None:
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            if i == retries - 1:
                # ここで例外を投げると数日の学習が死ぬ。書けなかったと言って続ける。
                # tmp は消さない。中身は完成しているので、あとから拾える。
                print(f" -> [Warn] {path} の置換に {retries} 回失敗しました ({exc})。"
                      f"{tmp} を残して続行します")
                return
            time.sleep(delay)
```

**`.tmp` を残すのが要点。** 13:48 のとき、残っていた `sl_train_state.pth.tmp` は
`torch.save` が成功した step 278,000 の完全なチェックポイントだった。
中身を確かめずに消したので 2,000 ステップを無駄にした。

## 3. `best_val` と重みファイルの不整合を塞ぐ

保存順は `path_base -> path_frozen -> path_metrics -> path_resume`。
途中で落ちると「重みは新しいのに `best_val` は古い」という状態になり、
次にもっと悪い値が出たときに良い重みを上書きする。実際に起きた
(step 278,000、val=0.99589 の重みに対し `best_val` は 0.9963 のまま)。

順序を入れ替えても直らない (逆順だと重みが永久に遅れる)。
`path_metrics` は `path_base` と一緒に書かれるので、そこから真値を読む:

```python
# 再開ブロックの中、best_val を復元したすぐ後に
if os.path.exists(path_metrics):
    try:
        disk = float(json.load(open(path_metrics, encoding="utf-8"))["val_loss"])
        if disk < best_val:
            print(f" -> [Resume] 重みファイルのほうが良い "
                  f"({disk:.4f} < {best_val:.4f})。best_val をそちらに合わせます")
            best_val = disk
    except Exception:
        pass
```

## 4. チェックポイントを検証から切り離す

現状チェックポイントは検証点でしか書かれない。val-interval=1000 で約 13 分間隔。
クラッシュ時の平均損失はその半分。検証とは独立に、例えば 500 ステップごとに
`path_resume` だけ書けば損失は半分以下になる (重みだけなので検証は要らない)。

## 5. `samples_per_sec` が 2.35 倍の過大評価

実測 343 に対し CSV は 807。進捗バーの「残り Xh」もこの値から計算されるので、
残り時間をずっと楽観的に報告していた。`throughput_start` のリセット周りを見直す。

## 6. 細かいもの

- `history` が再開をまたいで累積しない -> 最後の `training_curve_sl_v3.png` は
  最後の区間しか描かれない (CSV は完全なので描き直せる)
- RNG 状態が保存されない -> 再現性と増強の多様性に影響。正しさには影響しない

---

## 7. 修正を入れたら AWR 診断

**これが AWR と PPO の両方の可否を決める。** 詳細は `流水线进展.md` 八章・九章。

```
.venv\Scripts\python.exe awr_trainer.py --diagnose --device dml
```

見るのは「局内で層別したとき、TD 残差 δ が手の良し悪しを分けられるか」。
判定は三つ全部を要求する (どれか一つでは偽陽性が出る。乱数データで
|z|>2 だけを見たとき z=-2.03 で「信号あり」と誤判定した実績がある):

1. 効果量 |d| > 0.1
2. z < -4
3. 符号が負

- **通ったら**: AWR は「手」を区別できる。そのまま AWR 学習へ。
  さらに PPO の λ 消融 (0.95 -> 0.5 -> 0.2) も正当化される
  (`gae_lambda=0.95` は信用の射程が 20 手 ≒ 1 局まるごとで、
   一度も消融されていない)
- **落ちたら**: A は「局」しか区別できない。AWR の天井がそこで、
  PPO も同じ壁に当たる。選択的探索 (甲) に切り替える

## 8. 選択的探索 (甲)

立直後の押し引きだけを、belief head (AUC 0.769) を使って読む。
全幅探索はしない。SL の方策を土台に、危険度が高い局面だけ深く読む。
