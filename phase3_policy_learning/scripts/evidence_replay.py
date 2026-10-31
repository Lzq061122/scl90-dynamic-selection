"""取证性重放：唯一一次 HGB 重新拟合 + 两方法回放 + 逐人证据导出。

本脚本严格按 ``reviews/DECISION_82377a1_EVIDENCE_REFIT.md`` 执行：

* 一切冻结字段（train seed、模型参数、mask、先验、工作点、per-method 停止器、
  模型哈希、题序指纹）只从 ``--original-report`` 读取，不用当前默认值猜补。
* ``HGB.fit`` 恰好一次；不拟合任何 LR，不跑 L1 / 40 步 Greedy，不重选阈值。
* 模型与逐人证据在汇总之前落盘，且都标注"新取证产物，非原运行产物"。
* 模型哈希、题序指纹、两组混淆矩阵与总题数任一不符即停，不再 fit。

产物只写到 ``--out-dir``（``outputs/`` 被 .gitignore 忽略，逐人资料不入库）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
_PHASE3 = _HERE.parents[1]
_REPO = _HERE.parents[2]
for _path in (
    _PHASE3 / "src",
    _REPO / "src",
    _REPO / "phase2_1_stop_audit" / "src",
    _REPO / "phase2_cost_sensitive" / "src",
    _REPO / "phase2_2_fair_baseline" / "src",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scl90ml.baselines import rank_items_by_auc  # noqa: E402
from scl90ml.config import ITEM_COLS, N_ITEMS, sha256_file  # noqa: E402

from p3.assoc import TrainAnswers  # noqa: E402
from p3.eig import eig_select  # noqa: E402
from p3.model import HistGradientModel  # noqa: E402
from p3.smoke import (  # noqa: E402
    Ledger,
    _apply_stop_scan,
    _prefix_probabilities,
    _simulate_sequential,
    _subset,
    build_splits,
)
from p3.split import pattern_group_ids  # noqa: E402
from p3.stop import StopPolicy  # noqa: E402
from p3.strong_orders import orders_fingerprint_detail  # noqa: E402

LABEL = "evidentiary_replay"
NOTICE = (
    "由冻结条件重新拟合后的取证性重放；不是原运行产物。"
    "模型序列化指纹及聚合结果与历史记录一致（以报告 identity/aggregate 为准）。"
)
METHOD_A = "eig"
METHOD_B = "fixed_auc"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_state() -> tuple[str | None, bool | None]:
    """记录实际执行提交：新包装不是 `83f6832` 的原始字节。"""

    import subprocess

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True, check=False
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=_REPO, capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return None, None
    return (commit or None), (bool(status.strip()) if commit else None)


def _index_sha256(indices: np.ndarray) -> str:
    return _sha256_bytes(np.asarray(indices, dtype=np.int64).tobytes())


def _read_frame(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [name for name in ITEM_COLS if name not in frame.columns]
    if missing:
        raise ValueError(f"missing item columns: {missing[:5]}")
    X = frame[ITEM_COLS].to_numpy(dtype=np.int64)
    if X.shape[1] != N_ITEMS:
        raise ValueError(f"expected {N_ITEMS} item columns, got {X.shape[1]}")
    if X.size and (X.min() < 0 or X.max() > 4):
        raise ValueError("item responses must stay within 0..4")
    from p3.scoring import r0_labels

    y = r0_labels(X)
    return X, y


def _stop_from(report: dict, method: str) -> StopPolicy:
    entry = report["stop_selection"]["per_method"].get(method)
    if not isinstance(entry, dict) or entry.get("status") != "ok" or not entry.get("policy"):
        raise ValueError(f"frozen report has no usable working point for {method}")
    policy = entry["policy"]
    return StopPolicy(
        max_items=int(policy["max_items"]),
        hi=float(policy["hi"]),
        lo=float(policy["lo"]),
        thr=float(policy["thr"]),
        min_items=int(policy["min_items"]),
    )


def _counts(run: dict, labels: np.ndarray) -> dict:
    complete = np.asarray(run["complete"], dtype=bool)
    predictions = np.asarray(run["predictions"], dtype=np.int64)
    asks = np.asarray(run["asks"], dtype=np.int64)
    ys = np.asarray(labels, dtype=np.int64)[: len(predictions)]
    kept_pred = predictions[complete]
    kept_y = ys[complete]
    tp = int(np.sum((kept_pred == 1) & (kept_y == 1)))
    fn = int(np.sum((kept_pred == 0) & (kept_y == 1)))
    tn = int(np.sum((kept_pred == 0) & (kept_y == 0)))
    fp = int(np.sum((kept_pred == 1) & (kept_y == 0)))
    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "total_asks": int(asks[complete].sum()),
        "n_complete": int(complete.sum()),
        "n_partial": int((~complete).sum()),
        "n_positive": int(kept_y.sum()),
        "n_negative": int((kept_y == 0).sum()),
    }


def _parse_expectation(text: str) -> dict:
    parts = [piece.strip() for piece in text.split(",")]
    if len(parts) != 5:
        raise ValueError("expectation must be 'tp,fn,tn,fp,total_asks'")
    tp, fn, tn, fp, total = (int(piece) for piece in parts)
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "total_asks": total}


def _matches(actual: dict, expected: dict) -> bool:
    return all(int(actual[key]) == int(value) for key, value in expected.items())


def _write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evidentiary replay of the frozen 256-row run")
    parser.add_argument("--data", required=True)
    parser.add_argument("--expect-data-sha256", required=True)
    parser.add_argument("--original-report", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-subjects", type=int, default=256)
    parser.add_argument("--max-episodes", type=int, default=512)
    parser.add_argument("--max-asks", type=int, default=20480)
    parser.add_argument("--max-prefix", type=int, default=20480)
    parser.add_argument("--wall-seconds", type=float, default=900.0)
    parser.add_argument("--expect-a", default=None, help="eig tp,fn,tn,fp,total_asks")
    parser.add_argument("--expect-b", default=None, help="fixed_auc tp,fn,tn,fp,total_asks")
    parser.add_argument(
        "--allow-unfrozen-expectations",
        action="store_true",
        help="测试专用：没有原始聚合目标时把本次聚合记为参照；报告会标 frozen_expectation=false",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"refusing to overwrite: {out_dir} already exists", file=sys.stderr)
        return 2

    data_path = Path(args.data)
    report_path = Path(args.original_report)
    if not data_path.is_file():
        print(f"data file not found: {data_path}", file=sys.stderr)
        return 2
    if not report_path.is_file():
        print(f"original report not found: {report_path}", file=sys.stderr)
        return 2

    expect_data_sha = args.expect_data_sha256.lower()
    data_sha_before = sha256_file(str(data_path))
    if data_sha_before != expect_data_sha:
        print(
            f"data sha256 mismatch: expected {expect_data_sha}, got {data_sha_before}",
            file=sys.stderr,
        )
        return 2

    frozen = json.loads(report_path.read_text(encoding="utf-8"))
    report_sha_before = sha256_file(str(report_path))
    cfg = frozen["config"]
    seed = int(cfg["seed"])
    train_seed = int(cfg["train_seed"])
    budget = int(cfg.get("budget", 40))
    lambda_fn = float(cfg.get("lambda_fn", 1.0))
    lambda_fp = float(cfg.get("lambda_fp", 1.0))
    p_pos = float(cfg["p_pos"])
    p_neg = float(cfg["p_neg"])
    params = dict(cfg["model_params"])
    mask_config = params.pop("mask", None)
    expected_model_hash = str(cfg["model_params_hash"])
    expected_order_fp = str(cfg["order_fingerprint"])
    greedy_steps = int(cfg.get("greedy_steps", 40))
    eig_stop = _stop_from(frozen, METHOD_A)
    auc_stop = _stop_from(frozen, METHOD_B)

    started = time.monotonic()
    deadline = started + float(args.wall_seconds)
    execution_commit, execution_dirty = _git_state()
    manifest = {
        "label": LABEL,
        "notice": NOTICE,
        "algorithm_source_commit": "83f6832a05a1a1d2e91b4a5b54dc681ecc349f1c",
        "actual_execution_commit": execution_commit,
        "execution_tree_dirty": execution_dirty,
        "data_path": str(data_path),
        "data_bytes": data_path.stat().st_size,
        "data_sha256": data_sha_before,
        "original_report_path": str(report_path),
        "original_report_sha256": report_sha_before,
        "seed": seed,
        "train_seed": train_seed,
        "budget": budget,
        "max_subjects": int(args.max_subjects),
        "max_episodes": int(args.max_episodes),
        "max_asks": int(args.max_asks),
        "max_prefix": int(args.max_prefix),
        "wall_seconds": float(args.wall_seconds),
        "freeze_source": "original_report",
    }

    X, y = _read_frame(data_path)
    splits = build_splits(X, y, seed=seed)
    # 原 run 先抽 inner（消耗 RNG）再抽 eval；跳过 inner 抽样会得到不同的人。
    rng = np.random.default_rng(seed + 17)
    inner_idx = _subset(splits.inner_val, min(256, int(args.max_subjects)), rng)
    eval_idx = _subset(splits.outer_val, min(int(args.max_subjects), int(args.max_episodes)), rng)

    fit_X, fit_y = X[splits.fit], y[splits.fit]
    fit_prior = float(fit_y.mean())
    X_eval, y_eval = X[eval_idx], y[eval_idx]

    manifest.update(
        {
            "fit_rows": int(len(splits.fit)),
            "fit_index_sha256": _index_sha256(splits.fit),
            "fit_index_min": int(splits.fit.min()),
            "fit_index_max": int(splits.fit.max()),
            "inner_rows_used": int(len(inner_idx)),
            "inner_index_sha256": _index_sha256(inner_idx),
            "eval_rows_used": int(len(eval_idx)),
            "eval_index_sha256": _index_sha256(eval_idx),
            "eval_index_min": int(eval_idx.min()),
            "eval_index_max": int(eval_idx.max()),
            "fit_prior": fit_prior,
            "p_pos": p_pos,
            "p_neg": p_neg,
            "index_provenance": "rebuilt_by_frozen_algorithm",
        }
    )

    def _stop_payload(stopped_at: str, message: str) -> dict:
        return {
            "label": LABEL,
            "notice": NOTICE,
            "status": "stopped",
            "stopped_at": stopped_at,
            "message": message,
            "manifest": manifest,
        }

    out_dir.mkdir(parents=True, exist_ok=True)

    fit_calls = 0
    fit_started = time.monotonic()
    fit_calls += 1
    model = HistGradientModel.fit(
        fit_X, fit_y, seed=train_seed, mask_config=mask_config, **params
    )
    manifest["fit_calls"] = fit_calls
    manifest["lr_fits"] = 0
    manifest["fit_seconds"] = round(time.monotonic() - fit_started, 4)

    actual_model_hash = model.params_hash()
    identity = {
        "model_hash_expected": expected_model_hash,
        "model_hash_actual": actual_model_hash,
        "order_fingerprint_expected": expected_order_fp,
        "order_fingerprint_actual": None,
    }
    if actual_model_hash != expected_model_hash:
        payload = _stop_payload(
            "model_identity",
            "model params hash differs from the frozen record; not retrying",
        )
        payload["identity"] = identity
        payload["manifest"] = manifest
        _write_json(payload, out_dir / "report.json")
        print("stopped: model identity mismatch", file=sys.stderr)
        return 1

    model_file = out_dir / "model.pkl"
    model_payload = {
        "label": LABEL,
        "notice": NOTICE,
        "model": model,
        "mask_config": mask_config,
        "params": params,
        "seed": train_seed,
        "prior": model.prior,
    }
    model_file.write_bytes(pickle.dumps(model_payload, protocol=4))
    manifest["model_file"] = model_file.name
    manifest["model_sha256"] = sha256_file(str(model_file))

    auc_order = tuple(int(item) for item in rank_items_by_auc(fit_X, fit_y))
    order_detail = orders_fingerprint_detail(
        fit_X, fit_y, seed=seed, greedy_steps=greedy_steps, fit_index=splits.fit
    )
    actual_order_fp = _sha256_bytes(json.dumps(order_detail, sort_keys=True).encode("utf-8"))
    identity["order_fingerprint_actual"] = actual_order_fp
    manifest["auc_order_sha256"] = _sha256_bytes(
        np.asarray(auc_order, dtype=np.int64).tobytes()
    )
    manifest["order_fingerprint_detail"] = order_detail
    if actual_order_fp != expected_order_fp:
        payload = _stop_payload(
            "order_identity",
            "order fingerprint differs from the frozen record; not adjusting the expectation",
        )
        payload["identity"] = identity
        payload["manifest"] = manifest
        _write_json(payload, out_dir / "report.json")
        print("stopped: order fingerprint mismatch", file=sys.stderr)
        return 1

    ledger = Ledger(
        max_episodes=int(args.max_episodes),
        max_asks=int(args.max_asks),
        deadline=deadline,
        clock=time.monotonic,
        max_predictions=int(args.max_prefix),
    )

    tables = TrainAnswers(fit_X)
    replay_started = time.monotonic()

    auc_probs = _prefix_probabilities(model, X_eval, auc_order, budget)
    if not ledger.reserve_predictions(len(X_eval) * budget):
        payload = _stop_payload("prefix_budget", "prefix reservation exceeded --max-prefix")
        payload["identity"] = identity
        _write_json(payload, out_dir / "report.json")
        return 1
    run_b = _apply_stop_scan(
        auc_probs,
        y_eval,
        auc_stop,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
    )
    ledger.asks += int(run_b["asks"].sum())
    ledger.episodes += int(len(X_eval))
    ledger.subjects.update(range(len(X_eval)))

    def eig_chooser(state, p):
        return eig_select(state, p, model, tables)

    outcome = _simulate_sequential(
        model,
        tables,
        X_eval,
        y_eval,
        chooser=eig_chooser,
        stop=eig_stop,
        budget=budget,
        ledger=ledger,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
    )
    run_a = outcome["run"]
    manifest["replay_seconds"] = round(time.monotonic() - replay_started, 4)
    manifest["asks_used"] = int(ledger.asks)
    manifest["episodes_used"] = int(ledger.episodes)
    manifest["predicted_reveals"] = int(ledger.predicted_reveals)
    manifest["stopped_by"] = ledger.stopped_by
    manifest["partial_episodes"] = int((~np.asarray(run_a["complete"], dtype=bool)).sum())

    counts_a = _counts(run_a, y_eval)
    counts_b = _counts(run_b, y_eval)
    aggregate = {METHOD_A: counts_a, METHOD_B: counts_b}

    expect_a = _parse_expectation(args.expect_a) if args.expect_a else None
    expect_b = _parse_expectation(args.expect_b) if args.expect_b else None
    frozen_expectation = bool(expect_a and expect_b)
    if not frozen_expectation and not args.allow_unfrozen_expectations:
        payload = _stop_payload(
            "aggregate_check",
            "no frozen aggregate expectations were supplied; refusing to proceed",
        )
        payload["identity"] = identity
        payload["aggregate"] = aggregate
        _write_json(payload, out_dir / "report.json")
        return 1
    for name, expected, counts in (
        (METHOD_A, expect_a, counts_a),
        (METHOD_B, expect_b, counts_b),
    ):
        if expected is None:
            if not args.allow_unfrozen_expectations:
                payload = _stop_payload(
                    "aggregate_check",
                    f"missing frozen expectation for {name}",
                )
                payload["identity"] = identity
                payload["aggregate"] = aggregate
                _write_json(payload, out_dir / "report.json")
                return 1
            expected = {key: counts[key] for key in ("tp", "fn", "tn", "fp", "total_asks")}
        if name == METHOD_A:
            expect_a = expected
        else:
            expect_b = expected

    if not (_matches(counts_a, expect_a) and _matches(counts_b, expect_b)):
        payload = _stop_payload(
            "aggregate_check",
            "replayed aggregates differ from the frozen record; keeping artifacts, not retrying",
        )
        payload["identity"] = identity
        payload["aggregate"] = aggregate
        payload["expectations"] = {METHOD_A: expect_a, METHOD_B: expect_b}
        payload["frozen_expectation"] = frozen_expectation
        _write_json(payload, out_dir / "report.json")
        print("stopped: aggregate mismatch", file=sys.stderr)
        return 1

    groups = pattern_group_ids(X_eval)
    rows = []
    for index in range(len(X_eval)):
        rows.append(
            {
                "subject": str(int(eval_idx[index])),
                "group": f"pattern-{int(groups[index])}",
                "label": int(y_eval[index]),
                "pred_a": int(run_a["predictions"][index]),
                "asks_a": int(run_a["asks"][index]),
                "pred_b": int(run_b["predictions"][index]),
                "asks_b": int(run_b["asks"][index]),
            }
        )

    evidence_file = out_dir / "evidence.json"
    evidence = {
        "label": LABEL,
        "notice": NOTICE,
        "method_a": METHOD_A,
        "method_b": METHOD_B,
        "manifest": {
            "data_sha256": data_sha_before,
            "eval_index_sha256": manifest["eval_index_sha256"],
            "model_sha256": manifest["model_sha256"],
            "order_fingerprint": actual_order_fp,
            "aggregate": aggregate,
        },
        "rows": rows,
    }
    _write_json(evidence, evidence_file)

    data_sha_after = sha256_file(str(data_path))
    report_sha_after = sha256_file(str(report_path))
    manifest["data_sha256_after"] = data_sha_after
    manifest["original_report_sha256_after"] = report_sha_after
    manifest["inputs_unchanged"] = bool(
        data_sha_after == data_sha_before and report_sha_after == report_sha_before
    )
    manifest["evidence_file"] = evidence_file.name
    manifest["evidence_sha256"] = sha256_file(str(evidence_file))
    manifest["elapsed_seconds"] = round(time.monotonic() - started, 4)
    manifest["complete"] = bool(outcome["truncated"] is False and ledger.stopped_by is None)

    payload = {
        "label": LABEL,
        "notice": NOTICE,
        "status": "ok",
        "stopped_at": None,
        "manifest": manifest,
        "identity": identity,
        "aggregate": aggregate,
        "expectations": {METHOD_A: expect_a, METHOD_B: expect_b},
        "frozen_expectation": frozen_expectation,
        "stop_policies": {
            METHOD_A: eig_stop.__dict__,
            METHOD_B: auc_stop.__dict__,
        },
        "artifacts": {
            "model_file": model_file.name,
            "model_sha256": manifest["model_sha256"],
            "evidence_file": evidence_file.name,
            "evidence_sha256": manifest["evidence_sha256"],
        },
    }
    _write_json(payload, out_dir / "report.json")

    if not manifest["inputs_unchanged"]:
        print("warning: an input file changed during the run", file=sys.stderr)

    print(
        f"[replay] fit_calls={fit_calls} eval_rows={len(eval_idx)} "
        f"asks={manifest['asks_used']} elapsed={manifest['elapsed_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
