"""受限真实烟测的编排逻辑（策略与脚本解耦，便于测试）。

纪律：
- 只在 fit 分区拟合一次共同预测器；外层 test 分区全程不读。
- 每个方法在 inner-val 上、同一网格内、同一召回/特异约束下各自选停止工作点；
  另报一份所有方法共用的阈值作为消融对照。
- 受测者 / episode / ASK / 墙钟四道上限**在执行前**检查，先到停；
  `stopped_by` 取 `asks` / `episodes` / `wall` / `completed` 之一，不混用。
- ASK 额度统计评估阶段的真实揭示事件（含固定序/固定 K 的批量揭示），
  全答参考的 90 题单列 `reference_asks`，不冒充环境 ASK，
  inner-val 选参的前缀揭示单列 `predicted_reveals`。
"""

from __future__ import annotations

import time

import numpy as np

from scl90ml.config import BALANCED_ORDER, FIXED_ORDER

from .assoc import TrainAnswers
from .constants import (
    ASK_COST,
    DEFAULT_BUDGET,
    REASON_BUDGET,
    REASON_EARLY_NEGATIVE,
    REASON_EARLY_POSITIVE,
    SMOKE_MAX_ASKS,
    SMOKE_MAX_EPISODES,
    SMOKE_MAX_SUBJECTS,
    SMOKE_WALL_SECONDS,
    SPLIT_SEED,
    STOP_HI_GRID,
    STOP_LO_GRID,
    STOP_MIN_ITEMS,
    STOP_MIN_RECALL,
    STOP_MIN_SPECIFICITY,
    STOP_THR_GRID,
    TRAIN_SEED,
)
from .eig import eig_select
from .greedy import dynamic_risk_greedy
from .model import HistGradientModel
from .scoring import confusion, metrics_from_confusion, r0_labels
from .split import build_splits
from .state import empty_state
from .stop import StopPolicy, decide
from .stop_selection import select_constrained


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


def _adaptive_probability_matrix(model, X_block, *, chooser, budget: int) -> np.ndarray:
    """自适应策略自己的题序先逐 episode 走一遍，再对全部前缀批量预测。

    这里的逐题调用只用于决定"下一题问哪个"，属选参阶段的预测调用；
    揭示事件由调用方按 inner 行数 × 预算单列记入 `predicted_reveals`。
    """
    n_episodes, n_items = X_block.shape
    order = np.zeros((n_episodes, budget), dtype=np.int64)
    for i in range(n_episodes):
        state = empty_state(n_items)
        for n in range(budget):
            p = float(model.probability(state))
            item = int(chooser(state, p))
            order[i, n] = item - 1
            state = state.with_answer(item, int(X_block[i, item - 1]))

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
    """在已算好的前缀概率上扫描停止器（不做二次预测）。"""
    n_episodes = probabilities.shape[0]
    predictions = np.zeros(n_episodes, dtype=np.int64)
    asks = np.zeros(n_episodes, dtype=np.int64)
    rewards = np.zeros(n_episodes, dtype=float)
    reasons: dict[int, int] = {}
    last = probabilities.shape[1] - 1

    for i in range(n_episodes):
        decided = False
        for n in range(last + 1):
            p = float(probabilities[i, n])
            if n >= stop.max_items:
                prediction, reason = int(p >= stop.thr), REASON_BUDGET
            elif p >= stop.hi:
                prediction, reason = 1, REASON_EARLY_POSITIVE
            elif p <= stop.lo:
                prediction, reason = 0, REASON_EARLY_NEGATIVE
            else:
                continue
            predictions[i] = prediction
            asks[i] = n
            reasons[reason] = reasons.get(reason, 0) + 1
            rewards[i] = -ASK_COST * n + terminal_reward(
                prediction, int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg
            )
            decided = True
            break
        if not decided:
            # 额度把前缀压到 max_items 之前；用最后一列按阈值收尾，不抛错。
            p = float(probabilities[i, last])
            prediction = int(p >= stop.thr)
            predictions[i] = prediction
            asks[i] = last
            reasons[REASON_BUDGET] = reasons.get(REASON_BUDGET, 0) + 1
            rewards[i] = -ASK_COST * last + terminal_reward(
                prediction, int(labels[i]), lambda_fn, lambda_fp, p_pos, p_neg
            )

    return {"predictions": predictions, "asks": asks, "rewards": rewards, "reasons": reasons}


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
    idx = min(k, probabilities.shape[1] - 1)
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
    }


class Ledger:
    """全局资源账本：ASK 揭示、episode、受测者、墙钟，全部在执行前检查。"""

    def __init__(self, *, max_episodes: int, max_asks: int, deadline: float, clock) -> None:
        self.max_episodes = int(max_episodes)
        self.max_asks = int(max_asks)
        self.deadline = float(deadline)
        self.clock = clock
        self.asks = 0
        self.episodes = 0
        self.predicted_reveals = 0
        self.stopped_by: str | None = None
        self.skipped: list[str] = []

    def wall_hit(self) -> bool:
        return self.clock() >= self.deadline

    def record_skip(self, name: str, reason: str) -> None:
        """只登记被跳过的方法，不改全局停止原因（例如 val_infeasible）。"""
        self.skipped.append(name)

    def skip(self, name: str, reason: str) -> None:
        """跳过该方法，并把它作为全局停止原因（额度或墙钟耗尽）。"""
        if self.stopped_by is None:
            self.stopped_by = reason
        self.skipped.append(name)

    def plan(self, name: str, available_episodes: int, budget: int) -> tuple[int, int] | None:
        """分配 (episodes, prefix)；额度不足则登记原因并返回 None。"""
        if self.stopped_by is not None:
            self.skipped.append(name)
            return None
        if self.wall_hit():
            self.skip(name, "wall")
            return None
        asks_left = self.max_asks - self.asks
        if asks_left < 1:
            self.skip(name, "asks")
            return None
        episodes_left = self.max_episodes - self.episodes
        if episodes_left < 1:
            self.skip(name, "episodes")
            return None
        n_episodes = min(int(available_episodes), episodes_left)
        n_prefix = min(int(budget), asks_left // n_episodes)
        if n_prefix < 1:
            self.skip(name, "asks")
            return None
        return n_episodes, n_prefix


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
    """逐 episode 跑自适应策略，逐次揭示实时记账。"""
    n_episodes = X_block.shape[0]
    n_items = X_block.shape[1]
    predictions = np.zeros(n_episodes, dtype=np.int64)
    asks = np.zeros(n_episodes, dtype=np.int64)
    rewards = np.zeros(n_episodes, dtype=float)
    reasons: dict[int, int] = {}
    completed = 0
    truncated = False

    for i in range(n_episodes):
        if ledger.stopped_by is not None:
            break
        if ledger.wall_hit():
            ledger.stopped_by = "wall"
            break
        if ledger.episodes >= ledger.max_episodes:
            ledger.stopped_by = "episodes"
            break
        state = empty_state(n_items)
        prediction = 0
        reason = REASON_BUDGET
        n_asked = 0
        for n in range(budget + 1):
            p = float(model.probability(state))
            decision = decide(stop, p, n)
            if decision.stop:
                prediction = int(decision.prediction)
                reason = decision.reason
                break
            if ledger.asks >= ledger.max_asks:
                prediction = int(p >= stop.thr)
                reason = REASON_BUDGET
                truncated = True
                break
            item = int(chooser(state, p))
            state = state.with_answer(item, int(X_block[i, item - 1]))
            ledger.asks += 1
            n_asked += 1
        predictions[i] = prediction
        asks[i] = n_asked
        rewards[i] = -ASK_COST * n_asked + terminal_reward(
            prediction, int(y_block[i]), lambda_fn, lambda_fp, p_pos, p_neg
        )
        reasons[reason] = reasons.get(reason, 0) + 1
        ledger.episodes += 1
        completed += 1

    if completed < n_episodes and ledger.stopped_by is None:
        truncated = True

    return {
        "run": {
            "predictions": predictions[:completed],
            "asks": asks[:completed],
            "rewards": rewards[:completed],
            "reasons": reasons,
        },
        "truncated": truncated,
    }


def _summarise(policy: str, run: dict, labels: np.ndarray) -> dict:
    table = confusion(run["predictions"], labels)
    metrics = metrics_from_confusion(table)
    return {
        "policy": policy,
        "n_episodes": int(len(run["predictions"])),
        "mean_reward": float(np.mean(run["rewards"])),
        "mean_asks": float(np.mean(run["asks"])),
        "p90_asks": float(np.percentile(run["asks"], 90)),
        "total_asks": int(np.sum(run["asks"])),
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "ppv": metrics["ppv"],
        "npv": metrics["npv"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "stop_reasons": {str(k): int(v) for k, v in sorted(run["reasons"].items())},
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
) -> tuple[StopPolicy, dict]:
    """消融对照：自然升序前缀 + 最大平均奖励，供所有方法共享。"""
    order = tuple(range(1, X_inner.shape[1] + 1))
    probabilities = _prefix_probabilities(model, X_inner, order, budget)
    best: tuple[float, StopPolicy] | None = None
    for hi in STOP_HI_GRID:
        for lo in STOP_LO_GRID:
            for thr in STOP_THR_GRID:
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
                score = float(np.mean(run["rewards"]))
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
) -> tuple[StopPolicy, dict, dict, int]:
    """给每个方法在自己的 inner-val 前缀上、同一网格与同一约束下选工作点。"""
    shared_stop, shared_info = _select_stop(
        model,
        X_inner,
        y_inner,
        budget=budget,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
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
    asc = tuple(range(1, X_inner.shape[1] + 1))
    probs_asc = _prefix_probabilities(model, X_inner, asc, budget)
    orders = {
        "fixed_asc": asc,
        "fixed_balanced": tuple(int(v) for v in BALANCED_ORDER),
        "fixed_desc": tuple(range(X_inner.shape[1], 0, -1)),
    }
    per_method: dict[str, object] = {}
    for name, order in orders.items():
        probs = (
            probs_asc
            if order == asc
            else _prefix_probabilities(model, X_inner, order, budget)
        )
        per_method[name] = select_constrained(probs, y_inner, method=name, **common)
    for name, chooser in choosers.items():
        probs = _adaptive_probability_matrix(model, X_inner, chooser=chooser, budget=budget)
        per_method[name] = select_constrained(probs, y_inner, method=name, **common)
    # 敏感性对照（不入搜索）：同网格同约束，只把 min_items 提到 1。
    sensitivity = select_constrained(
        probs_asc, y_inner, method="fixed_asc", min_items=1, **common
    )
    return shared_stop, shared_info, per_method, int(shared_info["grid_size"]), sensitivity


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
    min_recall: float = STOP_MIN_RECALL,
    min_specificity: float = STOP_MIN_SPECIFICITY,
) -> dict:
    now = time.monotonic if clock is None else clock
    started = now()
    arr_X = np.asarray(X, dtype=np.int64)
    arr_y = np.asarray(y, dtype=np.int64)
    if arr_X.shape[1] != 90:
        raise ValueError("X must have 90 columns")
    if len(arr_X) != len(arr_y):
        raise ValueError("X and y must have the same length")
    if max_subjects < 1 or max_episodes < 1 or max_asks < 1 or wall_seconds <= 0:
        raise ValueError("limits must be positive")

    splits = build_splits(arr_X, arr_y, seed=seed)
    rng = np.random.default_rng(seed + 17)
    inner_idx = _subset(splits.inner_val, min(256, max_subjects), rng)
    eval_idx = _subset(splits.outer_val, min(max_subjects, max_episodes), rng)

    fit_X, fit_y = arr_X[splits.fit], arr_y[splits.fit]
    model = HistGradientModel.fit(fit_X, fit_y, seed=TRAIN_SEED, **(model_params or {}))
    tables = TrainAnswers(fit_X)

    p_pos = float(fit_y.mean())
    p_pos = max(p_pos, 1e-9)
    p_neg = max(1.0 - float(fit_y.mean()), 1e-9)

    effective_budget = int(min(budget, 90))
    deadline = started + float(wall_seconds)
    ledger = Ledger(
        max_episodes=max_episodes,
        max_asks=max_asks,
        deadline=deadline,
        clock=now,
    )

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

    if ledger.wall_hit():
        ledger.stopped_by = "wall"
        shared_stop = StopPolicy(
            max_items=effective_budget,
            hi=STOP_HI_GRID[0],
            lo=STOP_LO_GRID[0],
            thr=STOP_THR_GRID[0],
            min_items=STOP_MIN_ITEMS,
        )
        shared_info = {"order": "ascending", "grid_size": 0, "skipped": True}
        per_method: dict = {}
        grid_size = 0
        sensitivity = None
    else:
        shared_stop, shared_info, per_method, grid_size, sensitivity = _select_per_method(
            model,
            arr_X[inner_idx],
            arr_y[inner_idx],
            budget=effective_budget,
            choosers={"eig": eig_chooser, "dynamic_greedy": greedy_chooser},
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp,
            p_pos=p_pos,
            p_neg=p_neg,
            min_recall=min_recall,
            min_specificity=min_specificity,
        )
        ledger.predicted_reveals += int(len(inner_idx) * effective_budget * 5)

    def stop_for(name):
        fit = per_method.get(name)
        if fit is None or fit.policy is None:
            return None
        return fit.policy

    X_eval, y_eval = arr_X[eval_idx], arr_y[eval_idx]
    results: list[dict] = []

    for name, order in (
        ("fixed_asc", tuple(range(1, 91))),
        ("fixed_balanced", tuple(int(v) for v in BALANCED_ORDER)),
        ("fixed_desc", tuple(range(90, 0, -1))),
    ):
        chosen = stop_for(name)
        if chosen is None:
            ledger.record_skip(name, "val_infeasible")
            continue
        planned = ledger.plan(name, len(eval_idx), effective_budget)
        if planned is None:
            continue
        n_ep, n_prefix = planned
        probs = _prefix_probabilities(model, X_eval[:n_ep], order, n_prefix)
        ledger.predicted_reveals += int(probs.shape[0] * n_prefix)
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
        results.append(_summarise(name, run, y_eval[:n_ep]))
        if n_prefix < effective_budget and ledger.stopped_by is None:
            ledger.stopped_by = "asks"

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
        probs = _prefix_probabilities(model, X_eval[:n_ep], tuple(range(1, 91)), k)
        ledger.predicted_reveals += int(probs.shape[0] * k)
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
        results.append(_summarise(name, run, y_eval[:n_ep]))

    for name, chooser in (("eig", eig_chooser), ("dynamic_greedy", greedy_chooser)):
        chosen = stop_for(name)
        if chosen is None:
            ledger.record_skip(name, "val_infeasible")
            continue
        planned = ledger.plan(name, len(eval_idx), effective_budget)
        if planned is None:
            continue
        n_ep, _ = planned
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
        run = outcome["run"]
        if len(run["predictions"]):
            results.append(_summarise(name, run, y_eval[: len(run["predictions"])]))
        if outcome["truncated"] and ledger.stopped_by is None:
            ledger.stopped_by = "asks"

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
            results.append(_summarise(name, zero_run, labels))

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
            results.append(_summarise("all_ask_r0", full_run, labels))

    elapsed = now() - started
    if elapsed >= wall_seconds and ledger.stopped_by is None:
        ledger.stopped_by = "wall"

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
            "model_params": model.params(),
            "model_params_hash": model.params_hash(),
        },
        "diagnostics": {
            "empty_state_probability": float(model.probability(empty_state(90))),
            "train_prior": float(p_pos),
            "zero_ask_policies": [row["policy"] for row in results if row["mean_asks"] == 0.0],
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
                "min_recall": float(min_recall),
                "min_specificity": float(min_specificity),
            },
            "grid_size": int(grid_size),
            "selection_reveals": int(len(inner_idx) * effective_budget * 5),
            "sensitivity_min_items": (
                _fit_payload(sensitivity) | {"min_items": 1}
                if sensitivity is not None
                else {"status": "skipped", "policy": None, "inner": None, "min_items": 1}
            ),
        },
        "results": results,
        "limits": {
            "max_subjects": int(max_subjects),
            "max_episodes": int(max_episodes),
            "max_asks": int(max_asks),
            "wall_seconds": float(wall_seconds),
            "subjects_used": int(len(eval_idx)),
            "episodes_used": int(ledger.episodes),
            "asks_used": int(ledger.asks),
            "predicted_reveals": int(ledger.predicted_reveals),
            "reference_asks": int(90 * len(eval_idx)),
            "reference_asks_counted": False,
            "elapsed_seconds": float(elapsed),
            "stopped_by": ledger.stopped_by or "completed",
            "complete": bool(complete),
            "skipped_policies": list(ledger.skipped),
        },
        "test_partition_used": False,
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
