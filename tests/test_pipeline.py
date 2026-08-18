"""パイプラインの完了検出 (断点続行) の回帰テスト"""

import json
import os
import time
import types

import h5py
import numpy as np
import pytest

import run_pipeline as P


def _args(tmp_path):
    return types.SimpleNamespace(data=str(tmp_path / "data"), logs="unused")


def _write_split(directory, name, *, finished=True, schema=P.EXPECTED_SCHEMA, rows=8):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{name}_dataset.h5")
    with h5py.File(path, "w") as f:
        f.create_dataset("target_action", data=np.zeros(rows, dtype=np.int16))
        f.attrs["schema_version"] = schema
        if finished:
            # report は close() のときにだけ書かれる = 「書き終えた」signal
            f.attrs["report"] = json.dumps({"num_samples": rows})
    return path


def test_data_incomplete_when_a_split_is_missing(tmp_path):
    args = _args(tmp_path)
    _write_split(args.data, "train")
    done, reason = P.check_data(args)
    assert not done
    assert "val" in reason


def test_data_incomplete_when_a_split_is_mid_write(tmp_path):
    """
    回帰テスト: data_builder は train -> val -> test の順に書く。
    途中で止めると train は存在するが中身は不完全。
    ファイルの有無だけで判定すると『完了』と誤認して次に進んでしまう。
    """
    args = _args(tmp_path)
    _write_split(args.data, "train", finished=True)
    _write_split(args.data, "val", finished=True)
    _write_split(args.data, "test", finished=False)  # 書き込み途中
    done, reason = P.check_data(args)
    assert not done
    assert "書き込み途中" in reason


def test_data_rejects_old_schema(tmp_path):
    args = _args(tmp_path)
    for name in P.SPLITS:
        _write_split(args.data, name, schema=P.EXPECTED_SCHEMA - 1)
    done, reason = P.check_data(args)
    assert not done
    assert "schema_version" in reason


def test_data_rejects_empty_split(tmp_path):
    args = _args(tmp_path)
    for name in P.SPLITS:
        _write_split(args.data, name, rows=0)
    done, reason = P.check_data(args)
    assert not done
    assert "空" in reason


def test_data_complete_when_all_splits_finished(tmp_path):
    args = _args(tmp_path)
    for name in P.SPLITS:
        _write_split(args.data, name)
    done, reason = P.check_data(args)
    assert done, reason


def test_json_stage_detects_incomplete_content(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"other": 1}), encoding="utf-8")
    done, reason = P._check_json(str(path), "agari_rate")
    assert not done
    assert reason == "内容が不完全"

    path.write_text(json.dumps({"agari_rate": 0.99}), encoding="utf-8")
    done, _ = P._check_json(str(path), "agari_rate")
    assert done


def test_stage_status_marks_downstream_stale(tmp_path, monkeypatch):
    """上流をやり直したら、下流は『再実行が必要』と判定されること"""
    args = _args(tmp_path)
    for name in P.SPLITS:
        _write_split(args.data, name)

    sl_artifact = tmp_path / "sl.pth"
    sl_artifact.write_text("x", encoding="utf-8")

    monkeypatch.setitem(P.STAGE_SPECS["sl"], "check", lambda a: (True, ""))
    monkeypatch.setitem(P.STAGE_SPECS["sl"], "artifacts", lambda a: [str(sl_artifact)])

    status = P.stage_status("sl", args)
    assert status["done"] and not status["stale"]

    # データを作り直した (= 上流の方が新しい)
    time.sleep(0.02)
    for name in P.SPLITS:
        _write_split(args.data, name)

    status = P.stage_status("sl", args)
    assert status["done"]
    assert status["stale"]
    assert "上流" in status["reason"]


def test_ppo_is_always_pending():
    done, reason = P.check_ppo(None)
    assert not done
    assert "常に実行対象" in reason


def test_stage_order_is_a_valid_dependency_order():
    """依存先は必ず自分より前にあること"""
    for index, name in enumerate(P.ORDER):
        for dep in P.STAGE_SPECS[name]["deps"]:
            assert P.ORDER.index(dep) < index, f"{name} の依存 {dep} が後ろにある"


@pytest.mark.parametrize("name", P.ORDER)
def test_every_stage_is_fully_specified(name):
    spec = P.STAGE_SPECS[name]
    assert callable(spec["run"])
    assert callable(spec["check"])
    assert callable(spec["artifacts"])
    assert isinstance(spec["label"], str) and spec["label"]
