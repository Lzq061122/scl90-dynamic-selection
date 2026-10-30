"""冻结的一对方法（EIG 与 fixed_auc）的配对不确定性分析。

本模块只做后处理：输入是本地私有的逐人证据文件，不训练模型、不重选阈值、
不生成题序。组级重采样以"完全作答模式组"或可靠同人组为单位，组内记录一起进出，
不允许把组内多条记录当成独立样本。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

METHOD_A = "eig"
METHOD_B = "fixed_auc"
DEFAULT_DRAWS = 2000
DEFAULT_SEED = 20261031
TARGET_QUOTA_SECONDS = 300.0
UNITS = "group"
SENSITIVITY_UNITS = "subject"

__all__ = [
    "DEFAULT_DRAWS",
    "DEFAULT_SEED",
    "EvidenceError",
    "METHOD_A",
    "METHOD_B",
    "PairedRow",
    "aggregate",
    "check_against_frozen",
    "group_bootstrap",
    "load_evidence",
]


class EvidenceError(RuntimeError):
    """证据文件不满足配对分析前提。"""


@dataclass(frozen=True)
class PairedRow:
    subject: str
    group: str
    label: int
    pred_a: int
    asks_a: int
    pred_b: int
    asks_b: int


def _require_int(value: Any, field: str, *, low: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise EvidenceError(f"{field} must be an integer, got {value!r}")
    value = int(value)
    if low is not None and value < low:
        raise EvidenceError(f"{field} must be >= {low}, got {value}")
    return value


def load_evidence(path: str | Path) -> list[PairedRow]:
    """读取证据文件；ID 对齐、标签取值、题量非负都在这里拒绝。"""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise EvidenceError("evidence must be a JSON object")
    if payload.get("method_a") != METHOD_A or payload.get("method_b") != METHOD_B:
        raise EvidenceError(
            f"evidence must compare {METHOD_A} minus {METHOD_B}; "
            f"got {payload.get('method_a')!r} vs {payload.get('method_b')!r}"
        )
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise EvidenceError("evidence rows must be a non-empty list")

    rows: list[PairedRow] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_rows):
        if not isinstance(item, dict):
            raise EvidenceError(f"row {index} is not an object")
        for key in ("subject", "group", "label", "pred_a", "asks_a", "pred_b", "asks_b"):
            if key not in item:
                raise EvidenceError(f"row {index} is missing {key}")
        subject = str(item["subject"])
        group = str(item["group"])
        if not subject or not group:
            raise EvidenceError(f"row {index} has an empty subject or group")
        if subject in seen:
            raise EvidenceError(f"row {index} repeats subject {subject!r}; IDs are not aligned")
        seen.add(subject)
        label = _require_int(item["label"], f"row {index} label")
        if label not in (0, 1):
            raise EvidenceError(f"row {index} label must be 0 or 1, got {label}")
        pred_a = _require_int(item["pred_a"], f"row {index} pred_a")
        pred_b = _require_int(item["pred_b"], f"row {index} pred_b")
        if pred_a not in (0, 1) or pred_b not in (0, 1):
            raise EvidenceError(f"row {index} predictions must be 0 or 1")
        asks_a = _require_int(item["asks_a"], f"row {index} asks_a", low=0)
        asks_b = _require_int(item["asks_b"], f"row {index} asks_b", low=0)
        rows.append(PairedRow(subject, group, label, pred_a, asks_a, pred_b, asks_b))
    return rows


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _metrics(pairs: list[tuple[int, int, int, int]]) -> dict[str, Any]:
    tp = fn = tn = fp = 0
    asks = 0
    for label, pred, item_asks, _other in pairs:
        asks += item_asks
        if label == 1 and pred == 1:
            tp += 1
        elif label == 1:
            fn += 1
        elif pred == 1:
            fp += 1
        else:
            tn += 1
    n = tp + fn + tn + fp
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "total_asks": asks,
        "mean_asks": asks / n if n else None,
    }


def _difference(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    def diff(key: str) -> float | None:
        left, right = a[key], b[key]
        if left is None or right is None:
            return None
        return left - right

    return {
        "mean_asks": diff("mean_asks"),
        "recall": diff("recall"),
        "specificity": diff("specificity"),
        "fn": a["fn"] - b["fn"],
        "fp": a["fp"] - b["fp"],
    }


def _as_pairs(rows: list[PairedRow]) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    first = [(r.label, r.pred_a, r.asks_a, r.asks_b) for r in rows]
    second = [(r.label, r.pred_b, r.asks_b, r.asks_a) for r in rows]
    return first, second


def aggregate(rows: list[PairedRow]) -> dict[str, Any]:
    """点估计：两方法各自的绝对指标与差值（A 减 B）。"""

    if not rows:
        raise EvidenceError("cannot aggregate an empty evidence set")
    pairs_a, pairs_b = _as_pairs(rows)
    metric_a = _metrics(pairs_a)
    metric_b = _metrics(pairs_b)
    return {METHOD_A: metric_a, METHOD_B: metric_b, "delta": _difference(metric_a, metric_b)}


def check_against_frozen(
    rows: list[PairedRow],
    *,
    expected_a: tuple[int, int, int, int, int],
    expected_b: tuple[int, int, int, int, int],
) -> None:
    """与冻结运行的聚合值逐项对拍；不一致就别往下算。"""

    table = aggregate(rows)
    for name, expected in ((METHOD_A, expected_a), (METHOD_B, expected_b)):
        got = table[name]
        actual = (got["tp"], got["fn"], got["tn"], got["fp"], got["total_asks"])
        if tuple(actual) != tuple(int(v) for v in expected):
            raise EvidenceError(
                f"{name} does not reproduce the frozen run: got {actual}, expected {tuple(expected)}"
            )


def _group_index(rows: list[PairedRow]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for position, row in enumerate(rows):
        groups.setdefault(row.group, []).append(position)
    return groups


def _expand(groups: dict[str, list[int]], order: list[str]) -> list[int]:
    picks: list[int] = []
    for key in order:
        picks.extend(groups[key])
    return picks


def _interval(values: list[float]) -> list[float | None]:
    if not values:
        return [None, None]
    low, high = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])
    return [float(low), float(high)]


def _draw_metrics(rows: list[PairedRow], picks: list[int]) -> tuple[dict[str, float] | None, dict[str, Any]]:
    labels = np.asarray([rows[i].label for i in picks], dtype=int)
    if labels.size == 0 or labels.min() == labels.max():
        return None, {"valid": False, "reason": "single_class_draw"}
    subset = [rows[i] for i in picks]
    pairs_a, pairs_b = _as_pairs(subset)
    metric_a = _metrics(pairs_a)
    metric_b = _metrics(pairs_b)
    delta = _difference(metric_a, metric_b)
    if any(delta[k] is None for k in ("mean_asks", "recall", "specificity")):
        return None, {"valid": False, "reason": "undefined_metric"}
    return {"delta_asks": delta["mean_asks"], "delta_recall": delta["recall"],
            "delta_specificity": delta["specificity"]}, {"valid": True}


def _bootstrap(
    rows: list[PairedRow],
    groups: dict[str, list[int]],
    *,
    draws: int,
    seed: int,
    stratified: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    keys = sorted(groups)
    if stratified:
        positive = [g for g in keys if all(rows[i].label == 1 for i in groups[g])]
        negative = [g for g in keys if all(rows[i].label == 0 for i in groups[g])]
        strata = [positive, negative]
    else:
        strata = [keys]

    collected: dict[str, list[float]] = {"delta_asks": [], "delta_recall": [], "delta_specificity": []}
    invalid = 0
    for _ in range(int(draws)):
        order: list[str] = []
        for stratum in strata:
            if not stratum:
                order = []
                break
            picked = rng.integers(0, len(stratum), size=len(stratum))
            order.extend(stratum[int(pos)] for pos in picked)
        if not order:
            invalid += 1
            continue
        values, status = _draw_metrics(rows, _expand(groups, order))
        if not status["valid"]:
            invalid += 1
            continue
        for key, value in values.items():
            collected[key].append(float(value))
    valid = len(collected["delta_asks"])
    return {
        "draws_requested": int(draws),
        "draws_valid": valid,
        "draws_invalid": invalid,
        "draw_values": collected,
        "intervals": {key: _interval(values) for key, values in collected.items()},
    }


def _individual_bootstrap(rows: list[PairedRow], *, draws: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    labels = np.asarray([r.label for r in rows], dtype=int)
    collected: dict[str, list[float]] = {"delta_asks": [], "delta_recall": [], "delta_specificity": []}
    invalid = 0
    for _ in range(int(draws)):
        picks = rng.integers(0, len(rows), size=len(rows))
        picked = [int(p) for p in picks]
        drawn = labels[picked]
        if drawn.min() == drawn.max():
            invalid += 1
            continue
        values, status = _draw_metrics(rows, picked)
        if not status["valid"]:
            invalid += 1
            continue
        for key, value in values.items():
            collected[key].append(float(value))
    return {
        "units": SENSITIVITY_UNITS,
        "draws_requested": int(draws),
        "draws_valid": len(collected["delta_asks"]),
        "draws_invalid": invalid,
        "intervals": {key: _interval(values) for key, values in collected.items()},
    }


def group_bootstrap(
    rows: list[PairedRow],
    *,
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
    individual_sensitivity: bool = False,
) -> dict[str, Any]:
    """组级分层重采样；不能分层时退回全组抽样并如实标注。"""

    if not rows:
        raise EvidenceError("cannot bootstrap an empty evidence set")
    groups = _group_index(rows)
    mixed = [g for g, idx in groups.items() if len({rows[i].label for i in idx}) > 1]
    has_positive_groups = any(all(rows[i].label == 1 for i in idx) for idx in groups.values())
    has_negative_groups = any(all(rows[i].label == 0 for i in idx) for idx in groups.values())
    stratified = not mixed and has_positive_groups and has_negative_groups

    result = _bootstrap(rows, groups, draws=draws, seed=seed, stratified=stratified)
    sizes = sorted(len(idx) for idx in groups.values())
    point = aggregate(rows)
    payload: dict[str, Any] = {
        "scope": "paired_group_bootstrap",
        "comparison": f"{METHOD_A}_minus_{METHOD_B}",
        "post_hoc": True,
        "units": UNITS,
        "grouping": "group",
        "stratified": bool(stratified),
        "groups": {
            "n_groups": len(groups),
            "n_mixed_label_groups": len(mixed),
            "sizes": {
                "min": sizes[0],
                "median": float(np.median(sizes)),
                "max": sizes[-1],
            },
            "n_strata": 2 if stratified else 1,
        },
        "point": point,
        **result,
    }
    if individual_sensitivity:
        payload["individual_sensitivity"] = _individual_bootstrap(rows, draws=draws, seed=seed)
    return payload
