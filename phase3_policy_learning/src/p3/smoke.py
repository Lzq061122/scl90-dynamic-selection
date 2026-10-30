"""受限真实烟测的编排逻辑（策略与脚本解耦，便于测试）。

纪律：
- 只在 fit 分区拟合一次共同预测器；外层 test 分区全程不读。
- 停止阈值只在 inner-val 上选一次，所有策略共用同一实例与同一停止权利。
- 受测者 / episode / ASK / 墙钟四道上限先到停，并如实记录 stopped_by。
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
            raise RuntimeError("stop scan fell through without a decision")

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


def _simulate_sequential(
    model,
    tables,
    X_block,
    y_block,
    *,
    chooser,
    stop: StopPolicy,
    budget: int,
    max_asks: int,
    asks_used: int,
    deadline: float,
    lambda_fn: float,
    lambda_fp: float,
    p_pos: float,
    p_neg: float,
):
    """逐 episode 跑自适应策略；返回 (run, 新增 asks, 是否因墙钟中断)。"""
    n_episodes = X_block.shape[0]
    n_items = X_block.shape[1]
    predictions = np.zeros(n_episodes, dtype=np.int64)
    asks = np.zeros(n_episodes, dtype=np.int64)
    rewards = np.zeros(n_episodes, dtype=float)
    reasons: dict[int, int] = {}
    completed = 0

    for i in range(n_episodes):
        if time.monotonic() > deadline:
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
            if asks_used + n_asked + 1 > max_asks:
                prediction = int(p >= stop.thr)
                reason = REASON_BUDGET
                break
            item = int(chooser(state, p))
            state = state.with_answer(item, int(X_block[i, item - 1]))
            n_asked += 1
        predictions[i] = prediction
        asks[i] = n_asked
        rewards[i] = -ASK_COST * n_asked + terminal_reward(
            prediction, int(y_block[i]), lambda_fn, lambda_fp, p_pos, p_neg
        )
        reasons[reason] = reasons.get(reason, 0) + 1
        completed += 1

    truncated = completed < n_episodes
    return (
        {
            "predictions": predictions[:completed],
            "asks": asks[:completed],
            "rewards": rewards[:completed],
            "reasons": reasons,
        },
        int(asks[:completed].sum()),
        truncated,
    )


def _summarise(policy: str, run: dict, labels: np.ndarray) -> dict:
    table = confusion(run["predictions"], labels)
    metrics = metrics_from_confusion(table)
    return {
        "policy": policy,
        "n_episodes": int(len(run["predictions"])),
        "mean_reward": float(np.mean(run["rewards"])),
        "mean_asks": float(np.mean(run["asks"])),
        "p90_asks": float(np.percentile(run["asks"], 90)),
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
) -> dict:
    started = time.monotonic()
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
    eval_train_idx = _subset(
        splits.outer_val,
        min(max_subjects, max_episodes),
        rng,
    )
    eval_idx = eval_train_idx

    fit_X, fit_y = arr_X[splits.fit], arr_y[splits.fit]
    model = HistGradientModel.fit(fit_X, fit_y, seed=TRAIN_SEED, **(model_params or {}))
    tables = TrainAnswers(fit_X)

    p_pos = float(fit_y.mean())
    p_pos = max(p_pos, 1e-9)
    p_neg = max(1.0 - float(fit_y.mean()), 1e-9)

    effective_budget = int(min(budget, 90))
    stop, stop_info = _select_stop(
        model,
        arr_X[inner_idx],
        arr_y[inner_idx],
        budget=effective_budget,
        lambda_fn=lambda_fn,
        lambda_fp=lambda_fp,
        p_pos=p_pos,
        p_neg=p_neg,
    )

    X_eval, y_eval = arr_X[eval_idx], arr_y[eval_idx]
    deadline = started + float(wall_seconds)
    results: list[dict] = []
    asks_used = 0
    truncated = False

    ordered = [
        ("fixed_asc", _prefix_probabilities(model, X_eval, tuple(range(1, 91)), effective_budget)),
        (
            "fixed_balanced",
            _prefix_probabilities(model, X_eval, tuple(int(v) for v in BALANCED_ORDER), effective_budget),
        ),
        ("fixed_desc", _prefix_probabilities(model, X_eval, tuple(range(90, 0, -1)), effective_budget)),
    ]
    asc_probs = ordered[0][1]
    for name, probs in ordered:
        run = _apply_stop_scan(
            probs,
            y_eval,
            stop,
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp,
            p_pos=p_pos,
            p_neg=p_neg,
        )
        asks_used += int(run["asks"].sum())
        results.append(_summarise(name, run, y_eval))
        truncated = truncated or asks_used > max_asks

    for k in (10, 20, 30, 40):
        run = _apply_fixed_k(
            asc_probs,
            y_eval,
            k=k,
            thr=stop.thr,
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp,
            p_pos=p_pos,
            p_neg=p_neg,
        )
        asks_used += int(run["asks"].sum())
        results.append(_summarise(f"fixedK_{k}", run, y_eval))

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

    for name, chooser in (("eig", eig_chooser), ("dynamic_greedy", greedy_chooser)):
        run, extra_asks, was_truncated = _simulate_sequential(
            model,
            tables,
            X_eval,
            y_eval,
            chooser=chooser,
            stop=stop,
            budget=effective_budget,
            max_asks=max_asks,
            asks_used=asks_used,
            deadline=deadline,
            lambda_fn=lambda_fn,
            lambda_fp=lambda_fp,
            p_pos=p_pos,
            p_neg=p_neg,
        )
        asks_used += extra_asks
        if len(run["predictions"]):
            results.append(_summarise(name, run, y_eval[: len(run["predictions"])]))
        truncated = truncated or was_truncated

    zero_run = {
        "predictions": np.ones(len(y_eval), dtype=np.int64),
        "asks": np.zeros(len(y_eval), dtype=np.int64),
        "rewards": np.array(
            [
                0.0 if int(label) == 1 else -lambda_fp / p_neg
                for label in y_eval
            ],
            dtype=float,
        ),
        "reasons": {REASON_BUDGET: int(len(y_eval))},
    }
    results.append(_summarise("all_positive", zero_run, y_eval))

    zero_run = {
        "predictions": np.zeros(len(y_eval), dtype=np.int64),
        "asks": np.zeros(len(y_eval), dtype=np.int64),
        "rewards": np.array(
            [
                -lambda_fn / p_pos if int(label) == 1 else 0.0
                for label in y_eval
            ],
            dtype=float,
        ),
        "reasons": {REASON_BUDGET: int(len(y_eval))},
    }
    results.append(_summarise("all_negative", zero_run, y_eval))

    r0_pred = r0_labels(X_eval)
    full_run = {
        "predictions": r0_pred,
        "asks": np.full(len(y_eval), 90, dtype=np.int64),
        "rewards": np.array(
            [
                -ASK_COST * 90
                + terminal_reward(int(r0_pred[i]), int(y_eval[i]), lambda_fn, lambda_fp, p_pos, p_neg)
                for i in range(len(y_eval))
            ],
            dtype=float,
        ),
        "reasons": {REASON_BUDGET: int(len(y_eval))},
    }
    results.append(_summarise("all_ask_r0", full_run, y_eval))

    elapsed = time.monotonic() - started
    if elapsed >= wall_seconds:
        truncated = True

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
        "stop_selection": stop_info,
        "results": results,
        "limits": {
            "max_subjects": int(max_subjects),
            "max_episodes": int(max_episodes),
            "max_asks": int(max_asks),
            "wall_seconds": float(wall_seconds),
            "asks_used": int(asks_used),
            "episodes_used": int(len(eval_idx)),
            "elapsed_seconds": float(elapsed),
            "stopped_by": "wall" if truncated else "completed",
        },
        "test_partition_used": False,
    }


__all__ = ["run_smoke", "terminal_reward"]
