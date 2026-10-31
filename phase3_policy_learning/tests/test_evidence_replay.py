"""取证性重放：身份校验、导出对齐与失败即停。"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from p3.model import HistGradientModel
from p3.scoring import r0_labels
from p3.smoke import build_splits
from p3.strong_orders import orders_fingerprint_detail

PHASE3 = Path(__file__).resolve().parents[1]
REPO = PHASE3.parent
SCRIPT = PHASE3 / "scripts" / "evidence_replay.py"

SEED = 20261030
TRAIN_SEED = 20261101
BUDGET = 4
OVERRIDES = {"max_iter": 25, "learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 5}
MASK = {"k_grid": [0, 1, 5], "repeats": 1, "seed": 20261102}


def synthetic(n: int = 700, seed: int = 7):
    """标签必须是脚本自己会重算的 R0，否则两边 fit 的不是同一批类别。"""

    rng = np.random.default_rng(seed)
    X = (rng.random((n, 90)) < 0.2).astype(np.int64)
    high = rng.random(n) < 0.45
    X[high, :30] = rng.integers(3, 5, size=(int(high.sum()), 30))
    y = r0_labels(X)
    if y.min() == y.max():
        raise AssertionError("synthetic data must carry both classes")
    return X, y


def frozen_report(X, y, *, break_model=False, break_order=False):
    """构造"原报告"：脚本一切冻结字段都从这里读，测试不另给默认值。"""

    splits = build_splits(X, y, seed=SEED)
    fit_X, fit_y = X[splits.fit], y[splits.fit]
    model = HistGradientModel.fit(fit_X, fit_y, seed=TRAIN_SEED, mask_config=MASK, **OVERRIDES)
    detail = orders_fingerprint_detail(fit_X, fit_y, seed=SEED, greedy_steps=40, fit_index=splits.fit)
    fingerprint = hashlib.sha256(json.dumps(detail, sort_keys=True).encode("utf-8")).hexdigest()
    prior = float(fit_y.mean())
    return {
        "config": {
            "seed": SEED,
            "train_seed": TRAIN_SEED,
            "budget": BUDGET,
            "lambda_fn": 1.0,
            "lambda_fp": 1.0,
            "p_pos": max(prior, 1e-9),
            "p_neg": max(1.0 - prior, 1e-9),
            "model_params": {**OVERRIDES, "mask": MASK},
            "model_params_hash": ("0" * 64 if break_model else model.params_hash()),
            "order_fingerprint": ("0" * 64 if break_order else fingerprint),
            "order_fingerprint_detail": detail,
        },
        "stop_selection": {
            "per_method": {
                "eig": {
                    "status": "ok",
                    "policy": {"hi": 0.65, "lo": 0.05, "thr": 0.3, "min_items": 0, "max_items": BUDGET},
                },
                "fixed_auc": {
                    "status": "ok",
                    "policy": {"hi": 0.65, "lo": 0.1, "thr": 0.3, "min_items": 0, "max_items": BUDGET},
                },
            }
        },
    }


def write_inputs(tmp_path, X, y, report):
    data = tmp_path / "data.csv"
    header = ["source_row_index", "S1"] + [f"S{i}" for i in range(2, 91)]
    lines = [",".join(header)]
    for index, row in enumerate(X):
        lines.append(",".join([str(index)] + [str(int(v)) for v in row]))
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report_path = tmp_path / "original.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    return data, digest, report_path


def run_script(tmp_path, data, digest, report_path, out_name, *extra):
    out_dir = tmp_path / out_name
    command = [
        sys.executable,
        str(SCRIPT),
        "--data", str(data),
        "--expect-data-sha256", digest,
        "--original-report", str(report_path),
        "--out-dir", str(out_dir),
        "--max-subjects", "16",
        "--max-episodes", "64",
        "--max-asks", "512",
        "--max-prefix", "512",
        "--wall-seconds", "120",
        "--allow-unfrozen-expectations",
        *extra,
    ]
    done = subprocess.run(command, capture_output=True, text=True, cwd=str(PHASE3))
    return done, out_dir


def load_report(out_dir):
    return json.loads((out_dir / "report.json").read_text(encoding="utf-8"))


def test_replay_exports_aligned_evidence_for_two_methods(tmp_path):
    X, y = synthetic()
    report = frozen_report(X, y)
    data, digest, report_path = write_inputs(tmp_path, X, y, report)

    done, out_dir = run_script(tmp_path, data, digest, report_path, "replay")
    assert done.returncode == 0, done.stderr

    payload = json.loads((out_dir / "evidence.json").read_text(encoding="utf-8"))
    assert payload["method_a"] == "eig"
    assert payload["method_b"] == "fixed_auc"
    assert payload["label"] == "evidentiary_replay"
    assert "不是原运行产物" in payload["notice"]
    rows = payload["rows"]
    assert len(rows) == 16
    assert len({row["subject"] for row in rows}) == 16
    for row in rows:
        assert set(row) == {"subject", "group", "label", "pred_a", "asks_a", "pred_b", "asks_b"}
        assert row["pred_a"] in (0, 1) and row["pred_b"] in (0, 1)
        assert 0 <= row["asks_a"] <= BUDGET
        assert 0 <= row["asks_b"] <= BUDGET

    result = load_report(out_dir)
    assert result["status"] == "ok"
    assert result["label"] == "evidentiary_replay"
    assert result["manifest"]["fit_calls"] == 1
    assert result["manifest"]["lr_fits"] == 0
    assert result["manifest"]["max_subjects"] == 16
    assert result["artifacts"]["model_sha256"] == hashlib.sha256(
        (out_dir / "model.pkl").read_bytes()
    ).hexdigest()


def test_replay_stops_when_model_hash_does_not_match(tmp_path):
    X, y = synthetic()
    report = frozen_report(X, y, break_model=True)
    data, digest, report_path = write_inputs(tmp_path, X, y, report)

    done, out_dir = run_script(tmp_path, data, digest, report_path, "replay-bad-model")
    assert done.returncode == 1
    result = load_report(out_dir)
    assert result["status"] == "stopped"
    assert result["stopped_at"] == "model_identity"
    assert result["identity"]["model_hash_actual"] != result["identity"]["model_hash_expected"]
    assert not (out_dir / "evidence.json").exists()


def test_replay_stops_when_order_fingerprint_does_not_match(tmp_path):
    X, y = synthetic()
    report = frozen_report(X, y, break_order=True)
    data, digest, report_path = write_inputs(tmp_path, X, y, report)

    done, out_dir = run_script(tmp_path, data, digest, report_path, "replay-bad-order")
    assert done.returncode == 1
    result = load_report(out_dir)
    assert result["stopped_at"] == "order_identity"
    assert not (out_dir / "evidence.json").exists()


def test_replay_stops_when_frozen_aggregate_differs(tmp_path):
    X, y = synthetic()
    report = frozen_report(X, y)
    data, digest, report_path = write_inputs(tmp_path, X, y, report)

    done, out_dir = run_script(
        tmp_path, data, digest, report_path, "replay-bad-aggregate", "--expect-a", "1,0,0,0,1"
    )
    assert done.returncode == 1
    result = load_report(out_dir)
    assert result["stopped_at"] == "aggregate_check"
    assert not (out_dir / "evidence.json").exists()


def test_replay_refuses_an_existing_output_directory(tmp_path):
    X, y = synthetic()
    report = frozen_report(X, y)
    data, digest, report_path = write_inputs(tmp_path, X, y, report)
    (tmp_path / "occupied").mkdir()

    done, _ = run_script(tmp_path, data, digest, report_path, "occupied")
    assert done.returncode == 2
    assert "already exists" in (done.stderr + done.stdout)


def test_replay_rejects_data_whose_sha256_differs(tmp_path):
    X, y = synthetic()
    report = frozen_report(X, y)
    data, digest, report_path = write_inputs(tmp_path, X, y, report)
    forged = "f" * 64

    out_dir = tmp_path / "replay-bad-data"
    done = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--data", str(data),
            "--expect-data-sha256", forged,
            "--original-report", str(report_path),
            "--out-dir", str(out_dir),
            "--allow-unfrozen-expectations",
        ],
        capture_output=True,
        text=True,
        cwd=str(PHASE3),
    )
    assert done.returncode == 2
    assert forged in (done.stderr + done.stdout)
    assert not (out_dir / "evidence.json").exists()
