"""受限真实烟测的编排逻辑（策略与脚本解耦，便于测试）。

纪律：
- 只在 fit 分区拟合一次共同预测器；外层 test 分区全程不读。
- 每个方法在 inner-val 上、同一网格内、同一召回/特异约束下各自选停止工作点；
  另报一份所有方法共用的阈值作为消融对照。
- 受测者 / episode / ASK / 预计算揭示 / 墙钟五道上限**在执行前**检查，先到停；
  `stopped_by` 取 `asks` / `episodes` / `wall` / `predictions` / `completed` 之一。
- 额度只按完整预算分配：剩余 ASK 不够一整条预算时放弃该方法，不缩短策略预算、
  不把强制分类记成完整 episode。
- ASK 额度统计评估阶段的真实揭示事件（含固定序/固定 K 的批量揭示），
  全答参考单列 `reference_asks_theoretical` / `reference_rows_used`，不冒充环境 ASK，
  inner-val 选参的前缀揭示单列 `predicted_reveals`（另设独立上限）。
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from scl90ml.config import BALANCED_ORDER, FIXED_ORDER

from .assoc import TOP_K, TrainAnswers
from .constants import (
    ASK_COST,
    DEFAULT_BUDGET,
    DEFAULT_WORKPOINT,
    PRIMARY_METHODS,
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    SMOKE_MAX_ASKS,
    SMOKE_MAX_EPISODES,
    SMOKE_MAX_PREDICTIONS,
    SMOKE_MAX_SUBJECTS,
    SMOKE_WALL_SECONDS,
    SPLIT_SEED,
    STOP_HI_GRID,
    STOP_LO_GRID,
    STOP_MIN_ITEMS,
    STOP_MIN_RECALL,
    STOP_MIN_SPECIFICITY,
    STOP_THR_GRID,
    STRONG_ORDER_GREEDY_STEPS,
    TRAIN_SEED,
    WORKPOINTS,
)
from .calibration import brier_score, calibration_report, log_loss
from .eig import eig_select
from .evidence import EvidenceWriter, index_sha256
from .greedy import dynamic_risk_greedy
from .model import HistGradientModel
from .scoring import confusion, metrics_from_confusion, r0_labels
from .split import build_splits, pattern_group_ids
from .state import empty_state
from .stop import StopPolicy, decide
from .stop_selection import select_constrained
from .strong_orders import (
    orders_fingerprint,
    orders_fingerprint_detail,
    orders_for_fit,
    orders_for_fit_with_stats,
)


def terminal_reward(
    prediction: int,
    label: int,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> float:
    if prediction == 0 and label == 1:
        return -lambda_fn / p_pos
    if prediction == 1 and label == 0:
        return -lambda_fp / p_neg
    return 0.0


def _prefix_probabilities(model, X_block, order: tuple[int, ...], budget: int) -> np.ndarray:
    """返回 (n_episodes, budget+1)：第 n 列是只露 order[:n] 时的预测概率。"""
    n_episodes, n_items = X_block.shape
    rows = np.full((n_episodes, budget + 1, n_items), np.nan, dtype=float)
    for n in range(1, budget + 1):
        shown = [int(item) - 1 for item in order[:n]]
        rows[:, n, shown] = X_block[:, shown]
    return model.predict_matrix(rows.reshape(-1, n_items)).reshape(n_episodes, budget + 1)


def _adaptive_probability_matrix(model, X_block, *, chooser, budget: int, guard=None) -> np.ndarray:
    """自适应策略自己的题序先逐 episode 走一遍，再对全部前缀批量预测。

    逐受测者、逐题、单条预测与选题调用前后都检查 ``guard``（墙钟与额度），
    超过截止点不再发起下一次调用。这里的逐题调用只用于决定"下一题问哪个"；
    揭示事件由调用方按 inner 行数 × 预算单列记入 `predicted_reveals`。
    """
    n_episodes, n_items = X_block.shape
    order = np.zeros((n_episodes, budget), dtype=np.int64)
    for i in range(n_episodes):
        if guard is not None:
            guard()
        state = empty_state(n_items)
        for n in range(budget):
            p = float(model.probability(state))
            if guard is not None:
                guard()
            item = int(chooser(state, p))
            if guard is not None:
                guard()
            order[i, n] = item - 1
            state = state.with_answer(item, int(X_block[i, item - 1]))
        if guard is not None:
            guard()

    rows = np.full((n_episodes, budget + 1, n_items), np.nan, dtype=float)
    for n in range(1, budget + 1):
        cols = order[:, :n]
        values = np.take_along_axis(X_block, cols, axis=1)
        block = rows[:, n, :]
        np.put_along_axis(block, cols, values, axis=1)
    return model.predict_matrix(rows.reshape(-1, n_items)).reshape(n_episodes, budget + 1)


def _apply_stop_scan(
    probabilities: np.ndarray,
    labels: np.ndarray,
    stop: StopPolicy,
    *,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> dict:
    """在已算好的前缀概率上扫描停止器（不做二次预测）。

    与 ``_simulate_sequential`` 共用 ``stop.decide`` 这一份权威语义：
    ``min_items``、预算优先、等号分支全部来自同一实现。前缀被资源截断
    （未达 ``max_items`` 且未触发阈值）的 episode 记为 incomplete，
    不产生强制分类。
    """
    n_episodes = probabilities.shape[0]
    predictions = np.full(n_episodes, -1, dtype=np.int64)
    asks = np.zeros(n_episodes, dtype=np.int64)
    rewards = np.zeros(n_episodes, dtype=float)
    complete = np.zeros(n_episodes, dtype=bool)
    reasons: dict[int, int] = {}

    for i in range(n_episodes):
        for n in range(probabilities.shape[1]):
            decision = decide(stop, float(probabilities[i, n]), n)
            if not decision.stop:
                continue
            prediction = int(decision.prediction)
            predictions[i] = prediction
            asks[i] = n
            rewards[i] = -ASK_COST * n + terminal_reward(
                prediction, int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg
            )
            reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
            complete[i] = True
            break

    return {
        "predictions": predictions,
        "asks": asks,
        "rewards": rewards,
        "reasons": reasons,
        "complete": complete,
    }


def _apply_fixed_k(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    k: int,
    thr: float,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> dict:
    """前 k 题只 ASK，第 k 题后按 p>=thr 停止。"""
    n_episodes = probabilities.shape[0]
    last = probabilities.shape[1] - 1
    idx = min(k, last)
    predictions = (probabilities[:, idx] >= thr).astype(np.int64)
    asks = np.full(n_episodes, idx, dtype=np.int64)
    rewards = np.array(
        [
            -ASK_COST * idx
            + terminal_reward(int(predictions[i]), int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg)
            for i in range(n_episodes)
        ],
        dtype=float,
    )
    return {
        "predictions": predictions,
        "asks": asks,
        "rewards": rewards,
        "reasons": {REASON_BUDGET: int(n_episodes)},
        "complete": np.full(n_episodes, idx >= k, dtype=bool),
    }


class WallClockExpired(RuntimeError):
    """墙钟在开启下一次工作前已到期。"""


class Ledger:
    """全局资源账本：ASK 揭示、预计算揭示、episode、受测者、墙钟，全部在执行前检查。"""

    def __init__(
        self,
        *,
        max_episodes: int,
        max_asks: int,
        deadline: float,
        clock,
        max_predictions: int | None = None,
    ) -> None:
        self.max_episodes = int(max_episodes)
        self.max_asks = int(max_asks)
        self.deadline = float(deadline)
        self.clock = clock
        self.max_predictions = (
            None if max_predictions is None else int(max_predictions)
        )
        self.asks = 0
        self.episodes = 0
        self.predicted_reveals = 0
        self.subjects = set()
        self.stopped_by: str | None = None
        self.skipped: list[str] = []

    def wall_hit(self) -> bool:
        return self.clock() >= self.deadline

    def check_wall(self) -> None:
        """在开启下一次工作前检查；到期即抛，避免超时后继续调用。"""
        if self.wall_hit():
            if self.stopped_by is None:
                self.stopped_by = "wall"
            raise WallClockExpired("wall clock expired")

    def record_skip(self, name: str, reason: str) -> None:
        """只登记被跳过的方法，不改全局停止原因（例如 val_infeasible）。"""
        self.skipped.append(name)

    def skip(self, name: str, reason: str) -> None:
        """跳过该方法，并把它作为全局停止原因（额度或墙钟耗尽）。"""
        if self.stopped_by is None:
            self.stopped_by = reason
        self.skipped.append(name)

    def reserve_predictions(self, n: int) -> bool:
        """在执行前预留 n 次预计算揭示；预留失败时不记账、不执行。

        这是独立硬上限：只有确认额度够用才累加，调用方随后才允许构造并
        预测矩阵。因此超限时矩阵调用次数为 0，而不是先算完整块再报超限。
        """
        n = int(n)
        if self.max_predictions is not None and self.predicted_reveals + n > self.max_predictions:
            if self.stopped_by is None:
                self.stopped_by = "predictions"
            return False
        self.predicted_reveals += n
        return True

    def plan(self, name: str, available_episodes: int, budget: int) -> tuple[int, int] | None:
        """分配 (episodes, prefix)。

        只按**完整预算**分配 episode：资源不足一整条预算时不缩短策略预算，
        而是登记 asks 并放弃该方法，避免用强制分类冒充完整轨迹。
        """
        if self.stopped_by is not None:
            self.skipped.append(name)
            return None
        if self.wall_hit():
            self.skip(name, "wall")
            return None
        asks_left = self.max_asks - self.asks
        if asks_left < budget:
            self.skip(name, "asks")
            return None
        episodes_left = self.max_episodes - self.episodes
        if episodes_left < 1:
            self.skip(name, "episodes")
            return None
        n_episodes = min(int(available_episodes), episodes_left, asks_left // budget)
        if n_episodes < 1:
            self.skip(name, "asks")
            return None
        return n_episodes, int(budget)


def _simulate_sequential(
    model,
    tables,
    X_block,
    y_block,
    *,
    chooser,
    stop: StopPolicy,
    budget: int,
    ledger: Ledger,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
) -> dict:
    """逐 episode 跑自适应策略，逐次揭示实时记账。

    未能在 ``max_asks`` 或墙钟内走完的 episode 以 ``prediction=-1``、
    ``complete=False`` 保留在返回数组里，其 ASK 计入 ``partial_asks``；
    完整指标继续只统计 ``complete`` 行。
    """
    n_episodes = X_block.shape[0]
    n_items = X_block.shape[1]
    predictions: list[int] = []
    asks: list[int] = []
    rewards: list[float] = []
    complete: list[bool] = []
    subjects_list: list[int] = []
    reasons: dict[int, int] = {}
    truncated = False

    for i in range(n_episodes):
        if ledger.wall_hit():
            ledger.stopped_by = "wall"
            truncated = True
            break
        if ledger.episodes >= ledger.max_episodes:
            if ledger.stopped_by is None:
                ledger.stopped_by = "episodes"
            break
        state = empty_state(n_items)
        prediction = 0
        reason = REASON_BUDGET
        n_asked = 0
        finished = False
        for n in range(budget + 1):
            if ledger.wall_hit():
                ledger.stopped_by = "wall"
                truncated = True
                break
            p = float(model.probability(state))
            if ledger.wall_hit():
                ledger.stopped_by = "wall"
                truncated = True
                break
            decision = decide(stop, p, n)
            if decision.stop:
                prediction = int(decision.prediction)
                reason = decision.reason
                finished = True
                break
            if ledger.asks >= ledger.max_asks:
                truncated = True
                break
            item = int(chooser(state, p))
            if ledger.wall_hit():
                ledger.stopped_by = "wall"
                truncated = True
                break
            state = state.with_answer(item, int(X_block[i, item - 1]))
            ledger.asks += 1
            ledger.subjects.add(int(i))
            n_asked += 1
        if not finished:
            predictions.append(-1)
            asks.append(n_asked)
            rewards.append(0.0)
            complete.append(False)
            break
        predictions.append(prediction)
        asks.append(n_asked)
        rewards.append(
            -ASK_COST * n_asked
            + terminal_reward(prediction, int(y_block[i]), lambda_fn, lambda_fp, p_pos, p_neg)
        )
        complete.append(True)
        subjects_list.append(int(i))
        reasons[reason] = reasons.get(reason, 0) + 1
        ledger.episodes += 1

    if len(predictions) < n_episodes and ledger.stopped_by is None:
        truncated = True

    return {
        "run": {
            "predictions": np.asarray(predictions, dtype=np.int64),
            "asks": np.asarray(asks, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=float),
            "reasons": reasons,
            "complete": np.asarray(complete, dtype=bool),
            "subjects": np.asarray(subjects_list, dtype=np.int64),
        },
        "truncated": truncated,
    }


def _summarise(
    policy: str, run: dict, labels: np.ndarray, *, budget: int | None = None
) -> dict:
    """只统计完整 episode；不完整者单列 ``partial_episodes``，不产生指标。"""
    predictions = np.asarray(run["predictions"], dtype=np.int64)
    complete = run.get("complete")
    mask = (
        np.ones(len(predictions), dtype=bool)
        if complete is None
        else np.asarray(complete, dtype=bool)
    )
    idx = np.flatnonzero(mask)
    partial = int(len(predictions) - len(idx))
    asks_all = np.asarray(run["asks"], dtype=np.int64)
    partial_asks = int(np.sum(asks_all[~mask]))
    reasons = {str(k): int(v) for k, v in sorted(run["reasons"].items())}
    subjects = run.get("subjects")
    if subjects is None:
        # 每个 episode 对应一行受测者；固定序与固定 K 段按行分配，天然一对多。
        subjects = np.arange(len(predictions), dtype=np.int64)
    subjects = np.asarray(subjects, dtype=np.int64)
    if len(idx) == 0:
        return {
            "policy": policy,
            "role": "primary" if policy in PRIMARY_METHODS else "auxiliary",
            "n_episodes": 0,
            "partial_episodes": partial,
            "partial_asks": partial_asks,
            "n_subjects": 0,
            "mean_reward": None,
            "mean_asks": None,
            "median_asks": None,
            "p90_asks": None,
            "p95_asks": None,
            "total_asks": 0,
            "zero_ask_rate": None,
            "hit_budget_rate": None,
            "tp": None,
            "fn": None,
            "tn": None,
            "fp": None,
            "recall": None,
            "specificity": None,
            "ppv": None,
            "npv": None,
            "balanced_accuracy": None,
            "stop_reasons": reasons,
        }
    labels = np.asarray(labels, dtype=np.int64)[idx]
    predictions = predictions[idx]
    asks = asks_all[idx]
    rewards = np.asarray(run["rewards"], dtype=float)[idx]
    table = confusion(predictions, labels)
    metrics = metrics_from_confusion(table)
    hit_budget = None if budget is None else float(np.mean(asks >= int(budget)))
    n_subjects = len({int(value) for value in subjects[idx]})
    return {
        "policy": policy,
        "role": "primary" if policy in PRIMARY_METHODS else "auxiliary",
        "n_episodes": int(len(idx)),
        "partial_episodes": partial,
        "partial_asks": partial_asks,
        "n_subjects": n_subjects,
        "mean_reward": float(np.mean(rewards)),
        "mean_asks": float(np.mean(asks)),
        "median_asks": float(np.median(asks)),
        "p90_asks": float(np.percentile(asks, 90)),
        "p95_asks": float(np.percentile(asks, 95)),
        "total_asks": int(np.sum(asks)),
        "zero_ask_rate": float(np.mean(asks == 0)),
        "hit_budget_rate": hit_budget,
        "tp": int(table.tp),
        "fn": int(table.fn),
        "tn": int(table.tn),
        "fp": int(table.fp),
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "ppv": metrics["ppv"],
        "npv": metrics["npv"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "stop_reasons": reasons,
    }


def _select_stop(
    model,
    X_inner,
    y_inner,
    *,
    budget: int,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
    guard=None,
    probabilities=None,
) -> tuple[StopPolicy, dict]:
    """消融对照：自然升序前缀 + 最大平均奖励，供所有方法共享。"""
    order = tuple(range(1, X_inner.shape[1] + 1))
    if probabilities is None:
        probabilities = _prefix_probabilities(model, X_inner, order, budget)
    best: tuple[float, StopPolicy] | None = None
    total = 0
    for hi in STOP_HI_GRID:
        for lo in STOP_LO_GRID:
            for thr in STOP_THR_GRID:
                if guard is not None and total % 16 == 0:
                    guard()
                total += 1
                stop = StopPolicy(max_items=budget, hi=hi, lo=lo, thr=thr, min_items=STOP_MIN_ITEMS)
                run = _apply_stop_scan(
                    probabilities,
                    y_inner,
                    stop,
                    lambda_fn=lambda_fn,
                    lambda_fp=lambda_fp,
                    p_pos=p_pos,
                    p_neg=p_neg,
                )
                score = float(np.mean(run["rewards"][run["complete"]])) if run["complete"].any() else -np.inf
                if best is None or score > best[0] + 1e-12:
                    best = (score, stop)
    assert best is not None
    chosen = best[1]
    return chosen, {
        "hi": chosen.hi,
        "lo": chosen.lo,
        "thr": chosen.thr,
        "min_items": chosen.min_items,
        "max_items": chosen.max_items,
        "inner_mean_reward": best[0],
        "grid_size": len(STOP_HI_GRID) * len(STOP_LO_GRID) * len(STOP_THR_GRID),
        "order": "ascending",
    }


def _select_per_method(
    model,
    X_inner,
    y_inner,
    *,
    budget: int,
    choosers: dict,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
    min_recall: float,
    min_specificity: float,
    ledger: "Ledger",
    strong_orders: dict | None = None,
) -> tuple[StopPolicy, dict, dict, int, object, dict]:
    """给每个方法在自己的 inner-val 前缀上、同一网格与同一约束下选工作点。

    每次矩阵预测前后都检查墙钟与预计算上限；任何一次超时都抛
    ``WallClockExpired``，由调用方在已完成的方法上收尾，不再开启新工作。
    """

    def guard() -> None:
        ledger.check_wall()
        if ledger.stopped_by == "predictions":
            raise WallClockExpired("prediction budget exhausted")

    def prefix(order: tuple[int, ...]) -> np.ndarray:
        guard()
        if not ledger.reserve_predictions(X_inner.shape[0] * budget):
            raise WallClockExpired("prediction budget exhausted")
        probs = _prefix_probabilities(model, X_inner, order, budget)
        guard()
        return probs

    def adaptive(chooser) -> np.ndarray:
        guard()
        if not ledger.reserve_predictions(X_inner.shape[0] * budget):
            raise WallClockExpired("prediction budget exhausted")
        probs = _adaptive_probability_matrix(
            model, X_inner, chooser=chooser, budget=budget, guard=guard
        )
        guard()
        return probs

    asc = tuple(range(1, X_inner.shape[1] + 1))
    probs_asc = prefix(asc)
    shared_stop, shared_info = _select_stop(
        model,
        X_inner,
        y_inner,
        budget=budget,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
        guard=guard,
        probabilities=probs_asc,
    )
    common = dict(
        budget=budget,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
        min_recall=min_recall,
        min_specificity=min_specificity,
    )
    orders = {
        "fixed_asc": asc,
        "fixed_balanced": tuple(int(v) for v in BALANCED_ORDER),
        "fixed_desc": tuple(range(X_inner.shape[1], 0, -1)),
    }
    for key, label in (("auc", "fixed_auc"), ("l1", "fixed_l1"), ("greedy", "fixed_greedy")):
        order = (strong_orders or {}).get(key)
        if order is not None:
            orders[label] = tuple(int(v) for v in order)
    per_method: dict[str, object] = {}
    calibrations: dict[str, dict] = {}
    for name, order in orders.items():
        probs = probs_asc if order == asc else prefix(order)
        guard()
        per_method[name] = select_constrained(probs, y_inner, method=name, **common)
        calibrations[name] = _calibration_records(probs, y_inner)
    for name, chooser in choosers.items():
        probs = adaptive(chooser)
        guard()
        per_method[name] = select_constrained(probs, y_inner, method=name, **common)
        calibrations[name] = _calibration_records(probs, y_inner)
    # 敏感性对照（不入搜索）：同网格同约束，只把 min_items 提到 1。
    guard()
    sensitivity = select_constrained(
        probs_asc, y_inner, method="fixed_asc", min_items=1, **common
    )
    return (
        shared_stop,
        shared_info,
        per_method,
        int(shared_info["grid_size"]),
        sensitivity,
        calibrations,
    )


CALIBRATION_ITEM_COUNTS = (0, 1, 5, 10, 20, 40)


def _calibration_records(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """按题数分层收集 inner-val 概率记录；只读已算好的前缀矩阵，不额外预测。"""
    records = []
    for n in CALIBRATION_ITEM_COUNTS:
        if n >= probabilities.shape[1]:
            continue
        column = probabilities[:, n]
        for i in range(column.shape[0]):
            records.append({"n": n, "p": float(column[i]), "y": int(labels[i])})
    return calibration_report(records)


def _fit_payload(fit) -> dict:
    if fit.status != "ok" or fit.policy is None:
        return {"status": fit.status, "policy": None, "inner": None}
    policy = fit.policy
    return {
        "status": fit.status,
        "policy": {
            "hi": policy.hi,
            "lo": policy.lo,
            "thr": policy.thr,
            "min_items": policy.min_items,
            "max_items": policy.max_items,
        },
        "inner": fit.inner,
    }


def _subset(indices: np.ndarray, limit: int, rng) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    picked = rng.choice(len(indices), size=limit, replace=False)
    return indices[np.sort(picked)]


def _split_block(arr_X, indices, labels) -> dict:
    return {
        "n": int(len(indices)),
        "index_sha256": index_sha256(indices),
        "index_min": int(np.min(indices)) if len(indices) else None,
        "index_max": int(np.max(indices)) if len(indices) else None,
        "n_pos": int(np.sum(labels[indices])) if len(indices) else 0,
        "n_all_zero": int(np.sum(arr_X[indices].sum(axis=1) == 0)) if len(indices) else 0,
    }


def _evidence_meta(
    *,
    arr_X,
    arr_y,
    splits,
    inner_idx,
    eval_idx,
    seed: int,
    effective_budget: int,
    workpoint: str,
    effective_recall: float,
    effective_specificity: float,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
    model,
    strong_orders: dict,
    per_method: dict,
    extra: dict | None,
) -> dict:
    groups = pattern_group_ids(arr_X)
    group_sizes = np.bincount(groups)
    orders = {
        "fixed_asc": tuple(range(1, 91)),
        "fixed_balanced": tuple(int(v) for v in BALANCED_ORDER),
        "fixed_desc": tuple(range(90, 0, -1)),
    }
    for key, label in (("auc", "fixed_auc"), ("l1", "fixed_l1"), ("greedy", "fixed_greedy")):
        order = (strong_orders or {}).get(key)
        if order is not None:
            orders[label] = tuple(int(v) for v in order)
    return {
        **(extra or {}),
        "config": {
            "seed": int(seed),
            "train_seed": int(TRAIN_SEED),
            "budget": int(effective_budget),
            "workpoint": workpoint,
            "constraints": {"min_recall": effective_recall, "min_specificity": effective_specificity},
            "lambda_fn": float(lambda_fn),
            "lambda_fp": float(lambda_fp),
            "p_pos": float(p_pos),
            "p_neg": float(p_neg),
        },
        "split": {
            "seed": int(seed),
            "n_rows": int(len(arr_X)),
            "fit": _split_block(arr_X, splits.fit, arr_y),
            "inner": _split_block(arr_X, splits.inner_val, arr_y),
            "eval": _split_block(arr_X, splits.outer_val, arr_y),
            "outer_test_used": False,
            "groups": {
                "n_groups": int(len(group_sizes)),
                "n_singleton_groups": int(np.sum(group_sizes == 1)),
                "n_all_zero_rows": int(np.sum(arr_X.sum(axis=1) == 0)),
            },
        },
        "model": {
            "params": model.params(),
            "params_hash": model.params_hash(),
            "prior": float(model.prior),
            "seed": int(model.seed),
        },
        "q": {"version": "pairwise conditional mean", "top_k": int(TOP_K)},
        "orders": {
            name: {"head": list(order[:10]), "sha256": hashlib.sha256(np.asarray(order).tobytes()).hexdigest()}
            for name, order in orders.items()
        },
        "stops": {name: _fit_payload(fit) for name, fit in per_method.items()},
    }


def run_smoke(
    X,
    y,
    *,
    seed: int = SPLIT_SEED,
    max_subjects: int = SMOKE_MAX_SUBJECTS,
    max_episodes: int = SMOKE_MAX_EPISODES,
    max_asks: int = SMOKE_MAX_ASKS,
    wall_seconds: float = SMOKE_WALL_SECONDS,
    lambda_fn: float = 1.0,
    lambda_fp: float = 1.0,
    budget: int = DEFAULT_BUDGET,
    model_params: dict | None = None,
    clock=None,
    workpoint: str = DEFAULT_WORKPOINT,
    min_recall: float | None = None,
    min_specificity: float | None = None,
    max_predictions: int | None = SMOKE_MAX_PREDICTIONS,
    strong_orders: dict | None = None,
    greedy_steps: int = STRONG_ORDER_GREEDY_STEPS,
    evidence_dir=None,
    evidence_meta: dict | None = None,
) -> dict:
    if workpoint not in WORKPOINTS:
        raise ValueError(f"unknown workpoint: {workpoint}")
    wp_recall, wp_specificity = WORKPOINTS[workpoint]
    effective_recall = float(wp_recall if min_recall is None else min_recall)
    effective_specificity = float(
        wp_specificity if min_specificity is None else min_specificity
    )

    now = time.monotonic if clock is None else clock
    started = now()
    deadline = started + float(wall_seconds)
    arr_X = np.asarray(X, dtype=np.int64)
    arr_y = np.asarray(y, dtype=np.int64)
    if arr_X.shape[1] != 90:
        raise ValueError("X must have 90 columns")
    if len(arr_X) != len(arr_y):
        raise ValueError("X and y must have the same length")
    if max_subjects < 1 or max_episodes < 1 or max_asks < 1 or wall_seconds <= 0:
        raise ValueError("limits must be positive")

    effective_budget = int(min(budget, 90))
    ledger = Ledger(
        max_episodes=max_episodes,
        max_asks=max_asks,
        deadline=deadline,
        clock=now,
        max_predictions=max_predictions,
    )

    splits = build_splits(arr_X, arr_y, seed=seed)
    rng = np.random.default_rng(seed + 17)
    inner_idx = _subset(splits.inner_val, min(256, max_subjects), rng)
    eval_idx = _subset(splits.outer_val, min(max_subjects, max_episodes), rng)

    writer = None if evidence_dir is None else EvidenceWriter(evidence_dir)

    fit_X, fit_y = arr_X[splits.fit], arr_y[splits.fit]
    p_pos = max(float(fit_y.mean()), 1e-9)
    p_neg = max(1.0 - float(fit_y.mean()), 1e-9)

    # 拟合本身不可中断，是软时限的最大可超时粒度；已过期则不再新开拟合。
    order_generation_seconds = 0.0
    order_fingerprint = None
    order_lr_stats: dict = {}
    order_fingerprint_detail: dict | None = None
    if ledger.wall_hit():
        ledger.stopped_by = "wall"
        model = None
        tables = None
        strong_orders = {}
        shared_stop = StopPolicy(
            max_items=effective_budget,
            hi=STOP_HI_GRID[0],
            lo=STOP_LO_GRID[0],
            thr=STOP_THR_GRID[0],
            min_items=STOP_MIN_ITEMS,
        )
        shared_info = {"order": "ascending", "grid_size": 0, "skipped": True}
        per_method = {}
        calibrations = {}
        grid_size = 0
        sensitivity = None

        def _unavailable(state, p):
            raise WallClockExpired("wall clock expired")

        eig_chooser = greedy_chooser = _unavailable
    else:
        model = HistGradientModel.fit(fit_X, fit_y, seed=TRAIN_SEED, **(model_params or {}))
        tables = TrainAnswers(fit_X)
        if writer is not None:
            writer.write_model(model)

        # 强题序只由 fit 分区生成，内部 LR/CV 与贪心同样不可中断，
        # 因此与拟合同属软时限边界；生成后立即复查墙钟，超时则全部登记跳过。
        if ledger.wall_hit():
            strong_orders = {}
        else:
            if strong_orders is None:
                order_started = now()
                strong_orders, order_stats = orders_for_fit_with_stats(
                    fit_X,
                    fit_y,
                    seed=seed,
                    greedy_steps=int(greedy_steps),
                    skip_unavailable=True,
                )
                order_generation_seconds = now() - order_started
                order_lr_stats = dict(order_stats)
            else:
                strong_orders = {key: tuple(int(v) for v in order) for key, order in strong_orders.items()}
            order_fingerprint_detail = orders_fingerprint_detail(
                fit_X,
                fit_y,
                seed=seed,
                greedy_steps=int(greedy_steps),
                fit_index=splits.fit,
            )
            order_fingerprint = hashlib.sha256(
                json.dumps(order_fingerprint_detail, sort_keys=True).encode("utf-8")
            ).hexdigest()

        def eig_chooser(state, p):
            return eig_select(state, p, model, tables)

        def greedy_chooser(state, p):
            return dynamic_risk_greedy(
                state,
                p,
                model,
                tables,
                c_fn=lambda_fn / p_pos,
                c_fp=lambda_fp / p_neg,
            )

        try:
            (
                shared_stop,
                shared_info,
                per_method,
                grid_size,
                sensitivity,
                calibrations,
            ) = _select_per_method(
                model,
                arr_X[inner_idx],
                arr_y[inner_idx],
                budget=effective_budget,
                choosers={"eig": eig_chooser, "dynamic_greedy": greedy_chooser},
                lambda_fn=lambda_fn,
                lambda_fp=lambda_fp,
                p_pos=p_pos,
                p_neg=p_neg,
                min_recall=effective_recall,
                min_specificity=effective_specificity,
                ledger=ledger,
                strong_orders=strong_orders,
            )
        except WallClockExpired:
            shared_stop = StopPolicy(
                max_items=effective_budget,
                hi=STOP_HI_GRID[0],
                lo=STOP_LO_GRID[0],
                thr=STOP_THR_GRID[0],
                min_items=STOP_MIN_ITEMS,
            )
            shared_info = {"order": "ascending", "grid_size": 0, "skipped": True}
            per_method = {}
            calibrations = {}
            grid_size = 0
            sensitivity = None

    selection_reveals = int(ledger.predicted_reveals)

    def stop_for(name):
        fit = per_method.get(name)
        if fit is None or fit.policy is None:
            return None
        return fit.policy

    X_eval, y_eval = arr_X[eval_idx], arr_y[eval_idx]
    results: list[dict] = []

    if writer is not None and model is not None:
        writer.write_meta(
            _evidence_meta(
                arr_X=arr_X,
                arr_y=arr_y,
                splits=splits,
                inner_idx=inner_idx,
                eval_idx=eval_idx,
                seed=seed,
                effective_budget=effective_budget,
                workpoint=workpoint,
                effective_recall=effective_recall,
                effective_specificity=effective_specificity,
                lambda_fn=lambda_fn,
                lambda_fp=lambda_fp,
                p_pos=p_pos,
                p_neg=p_neg,
                model=model,
                strong_orders=strong_orders or {},
                per_method=per_method,
                extra=evidence_meta,
            )
        )
    eval_groups = pattern_group_ids(arr_X)[eval_idx]

    fixed_orders = [
        ("fixed_asc", tuple(range(1, 91))),
        ("fixed_balanced", tuple(int(v) for v in BALANCED_ORDER)),
        ("fixed_desc", tuple(range(90, 0, -1))),
    ]
    for key, label in (("auc", "fixed_auc"), ("l1", "fixed_l1"), ("greedy", "fixed_greedy")):
        order = (strong_orders or {}).get(key)
        if order is None:
            ledger.record_skip(label, "order_unavailable")
            continue
        fixed_orders.append((label, tuple(int(v) for v in order)))

    for name, order in fixed_orders:
        chosen = stop_for(name)
        if chosen is None:
            ledger.record_skip(name, "val_infeasible")
            continue
        planned = ledger.plan(name, len(eval_idx), effective_budget)
        if planned is None:
            continue
        n_ep, n_prefix = planned
        try:
            ledger.check_wall()
        except WallClockExpired:
            break
        if not ledger.reserve_predictions(n_ep * n_prefix):
            break
        probs = _prefix_probabilities(model, X_eval[:n_ep], order, n_prefix)
        run = _apply_stop_scan(
            probs,
            y_eval[:n_ep],
            chosen,
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp,
            p_pos=p_pos,
            p_neg=p_neg,
        )
        ledger.asks += int(run["asks"].sum())
        ledger.episodes += n_ep
        ledger.subjects.update(range(n_ep))
        if writer is not None:
            writer.append_policy(name, run, eval_idx[:n_ep], y_eval[:n_ep], eval_groups[:n_ep])
        results.append(_summarise(name, run, y_eval[:n_ep], budget=effective_budget))

    for k in (10, 20, 30, 40):
        if k > effective_budget:
            continue
        name = f"fixedK_{k}"
        planned = ledger.plan(name, len(eval_idx), effective_budget)
        if planned is None:
            continue
        n_ep, n_prefix = planned
        if k > n_prefix:
            ledger.skipped.append(name)
            continue
        try:
            ledger.check_wall()
        except WallClockExpired:
            break
        if not ledger.reserve_predictions(n_ep * k):
            break
        probs = _prefix_probabilities(model, X_eval[:n_ep], tuple(range(1, 91)), k)
        run = _apply_fixed_k(
            probs,
            y_eval[:n_ep],
            k=k,
            thr=shared_stop.thr,
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp,
            p_pos=p_pos,
            p_neg=p_neg,
        )
        ledger.asks += int(run["asks"].sum())
        ledger.episodes += n_ep
        ledger.subjects.update(range(n_ep))
        if writer is not None:
            writer.append_policy(name, run, eval_idx[:n_ep], y_eval[:n_ep], eval_groups[:n_ep])
        results.append(_summarise(name, run, y_eval[:n_ep], budget=effective_budget))

    for name, chooser in (("eig", eig_chooser), ("dynamic_greedy", greedy_chooser)):
        chosen = stop_for(name)
        if chosen is None:
            ledger.record_skip(name, "val_infeasible")
            continue
        planned = ledger.plan(name, len(eval_idx), effective_budget)
        if planned is None:
            continue
        n_ep, _ = planned
        try:
            outcome = _simulate_sequential(
                model,
                tables,
                X_eval[:n_ep],
                y_eval[:n_ep],
                chooser=chooser,
                stop=chosen,
                budget=effective_budget,
                ledger=ledger,
                lambda_fn=lambda_fn,
                lambda_fp=lambda_fp,
                p_pos=p_pos,
                p_neg=p_neg,
            )
        except WallClockExpired:
            break
        run = outcome["run"]
        n_done = len(run["predictions"])
        if writer is not None:
            writer.append_policy(name, run, eval_idx[:n_done], y_eval[:n_done], eval_groups[:n_done])
        results.append(_summarise(name, run, y_eval[: len(run["predictions"])], budget=effective_budget))
        if outcome["truncated"] and ledger.stopped_by is None:
            ledger.stopped_by = "asks"

    reference_rows = 0
    if ledger.stopped_by is None:
        for name, positive in (("all_positive", True), ("all_negative", False)):
            if ledger.wall_hit():
                ledger.stopped_by = "wall"
                break
            episodes_left = ledger.max_episodes - ledger.episodes
            if episodes_left < 1:
                ledger.stopped_by = "episodes"
                break
            n_ep = min(len(eval_idx), episodes_left)
            labels = y_eval[:n_ep]
            predictions = np.full(n_ep, 1 if positive else 0, dtype=np.int64)
            zero_run = {
                "predictions": predictions,
                "asks": np.zeros(n_ep, dtype=np.int64),
                "rewards": np.array(
                    [
                        terminal_reward(int(predictions[i]), int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg)
                        for i in range(n_ep)
                    ],
                    dtype=float,
                ),
                "reasons": {REASON_BUDGET: int(n_ep)},
            }
            ledger.episodes += n_ep
            ledger.subjects.update(range(n_ep))
            if writer is not None:
                writer.append_policy(name, zero_run, eval_idx[:n_ep], labels, eval_groups[:n_ep])
            results.append(_summarise(name, zero_run, labels, budget=effective_budget))

        if ledger.stopped_by is None:
            n_ep = min(len(eval_idx), ledger.max_episodes - ledger.episodes)
            labels = y_eval[:n_ep]
            r0_pred = r0_labels(X_eval[:n_ep])
            full_run = {
                "predictions": r0_pred,
                "asks": np.full(n_ep, 90, dtype=np.int64),
                "rewards": np.array(
                    [
                        -ASK_COST * 90
                        + terminal_reward(int(r0_pred[i]), int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg)
                        for i in range(n_ep)
                    ],
                    dtype=float,
                ),
                "reasons": {REASON_BUDGET: int(n_ep)},
            }
            ledger.episodes += n_ep
            ledger.subjects.update(range(n_ep))
            reference_rows = n_ep
            if writer is not None:
                writer.append_policy("all_ask_r0", full_run, eval_idx[:n_ep], labels, eval_groups[:n_ep])
            results.append(_summarise("all_ask_r0", full_run, labels, budget=90))

    elapsed = now() - started
    if elapsed >= wall_seconds and ledger.stopped_by is None:
        ledger.stopped_by = "wall"

    inner_labels = arr_y[inner_idx]
    inner_prior = float(np.mean(arr_y[splits.fit]))
    prior_vector = np.full(inner_labels.shape[0], inner_prior, dtype=float)
    partial_episodes = int(sum(int(row.get("partial_episodes") or 0) for row in results))

    evidence_summary = None
    if writer is not None:
        evidence_summary = writer.finalize()

    complete = ledger.stopped_by is None and bool(results)
    return {
        "config": {
            "seed": int(seed),
            "train_seed": TRAIN_SEED,
            "budget": effective_budget,
            "lambda_fn": float(lambda_fn),
            "lambda_fp": float(lambda_fp),
            "p_pos": float(p_pos),
            "p_neg": float(p_neg),
            "n_items": int(arr_X.shape[1]),
            "workpoint": workpoint,
            "constraints": {
                "min_recall": float(effective_recall),
                "min_specificity": float(effective_specificity),
            },
            "model_params": (model.params() if model is not None else dict(model_params or {})),
            "model_params_hash": (model.params_hash() if model is not None else None),
            "order_fingerprint": order_fingerprint,
            "order_fingerprint_detail": order_fingerprint_detail,
            "greedy_steps": int(greedy_steps),
        },
        "diagnostics": {
            "empty_state_probability": (
                None if model is None else float(model.probability(empty_state(90)))
            ),
            "train_prior": float(p_pos),
            "zero_ask_policies": [
                row["policy"] for row in results if row.get("mean_asks") == 0.0
            ],
        },
        "split": {
            "fit": int(len(splits.fit)),
            "inner_val": int(len(splits.inner_val)),
            "outer_val": int(len(splits.outer_val)),
            "outer_test": "not_used",
            "inner_val_used": int(len(inner_idx)),
            "outer_val_used": int(len(eval_idx)),
            "eval_prevalence": float(np.mean(y_eval)),
        },
        "stop_selection": {
            "shared": _fit_payload_dict(shared_info, shared_stop, per_method),
            "per_method": {name: _fit_payload(fit) for name, fit in per_method.items()},
            "constraints": {
                "min_recall": float(effective_recall),
                "min_specificity": float(effective_specificity),
            },
            "grid_size": int(grid_size),
            "selection_reveals": int(selection_reveals),
            "sensitivity_min_items": (
                _fit_payload(sensitivity) | {"min_items": 1}
                if sensitivity is not None
                else {"status": "skipped", "policy": None, "inner": None, "min_items": 1}
            ),
        },
        "calibration": {
            "scope": "inner_val_only",
            "by_method": calibrations,
            "fit_prior_baseline": {
                "n": int(inner_labels.shape[0]),
                "p": inner_prior,
                "observed_rate": float(np.mean(inner_labels)),
                "brier": float(brier_score(prior_vector, inner_labels)),
                "log_loss": float(log_loss(prior_vector, inner_labels)),
            },
        },
        "results": results,
        "limits": {
            "max_subjects": int(max_subjects),
            "max_episodes": int(max_episodes),
            "max_asks": int(max_asks),
            "max_predictions": (
                None if ledger.max_predictions is None else int(ledger.max_predictions)
            ),
            "wall_seconds": float(wall_seconds),
            "subjects_sampled": int(len(eval_idx)),
            "subjects_used": int(len(ledger.subjects)),
            "episodes_used": int(ledger.episodes),
            "asks_used": int(ledger.asks),
            "predicted_reveals": int(ledger.predicted_reveals),
            "partial_episodes": partial_episodes,
            "reference_asks_theoretical": int(90 * len(eval_idx)),
            "reference_rows_used": int(reference_rows),
            "reference_asks_counted": False,
            "elapsed_seconds": float(elapsed),
            "order_generation_seconds": float(order_generation_seconds),
            "order_lr_fits": int(order_lr_stats.get("lr_fits", 0)),
            "order_lr_fits_upper_bound": int(
                order_lr_stats.get("lr_fits_upper_bound", 0)
            ),
            "order_lr_stats": dict(order_lr_stats),
            "stopped_by": ledger.stopped_by or "completed",
            "complete": bool(complete),
            "skipped_policies": list(ledger.skipped),
        },
        "test_partition_used": False,
        "evidence": evidence_summary,
    }


def _fit_payload_dict(shared_info: dict, shared_stop: StopPolicy, per_method: dict) -> dict:
    return {
        "status": "ok",
        "policy": {
            "hi": shared_stop.hi,
            "lo": shared_stop.lo,
            "thr": shared_stop.thr,
            "min_items": shared_stop.min_items,
            "max_items": shared_stop.max_items,
        },
        "inner": {
            "inner_mean_reward": shared_info.get("inner_mean_reward"),
            "grid_size": shared_info.get("grid_size", 0),
            "order": shared_info.get("order", "ascending"),
        },
    }


__all__ = ["run_smoke", "terminal_reward"]
