"""批量锁步回放引擎。

设计要点
--------
1. **轨迹与停止解耦**：先按策略生成 (n, K+1) 的概率轨迹 PS 与已问题目计划，
   再用任意停止规则离线套用。这样同一份轨迹可服务多个预算点与阈值组合，
   且与 Phase 2 / 2.1 的 `PS + apply_stop` 口径一致，便于配对比较。
2. **防泄漏**：状态矩阵 Z 只包含已问题目，未答位置恒为 NaN；取值只在
   “提问”发生的同一步写入。策略对象只能看到 Z 与 asked，看不到完整答卷 X。
3. **停止语义**：与 `phase2_1_stop_audit/src/p21/stop_semantics.py` 一致——
   预算判定优先于早停；早停只在 n_answered >= min_items 时允许；
   提前判阴判阳各自可开关。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import N_ITEMS

REASON_ASK = 0
REASON_BUDGET = 1
REASON_EARLY_POSITIVE = 2
REASON_EARLY_NEGATIVE = 3


@dataclass(frozen=True)
class StopRule:
    mode: str = "S3"          # S0 无早停 | S1 仅早停阳 | S2 仅早停阴 | S3 双向
    max_items: int = 20
    hi: float = 2.0
    lo: float = -1.0
    thr: float = 0.5
    min_items: int = 1

    @property
    def allow_positive(self) -> bool:
        return self.mode in ("S1", "S3")

    @property
    def allow_negative(self) -> bool:
        return self.mode in ("S2", "S3")

    @property
    def early_stop_enabled(self) -> bool:
        return self.mode != "S0"


def apply_stop(
    PS: np.ndarray,
    rule: StopRule,
    k_total: int | None = None,
) -> dict[str, np.ndarray]:
    """把停止规则套到概率轨迹上。

    参数
    ----
    PS : (n, K+1) 概率轨迹，第 k 列是已答 k 题时的阳性概率。
    rule : 停止规则（max_items 为预算点）。
    k_total : 轨迹可用步数，默认 PS.shape[1]-1。

    返回 cost / pred / reason / stopped_early_negative。
    """
    PS = np.asarray(PS, dtype=float)
    if PS.ndim != 2:
        raise ValueError("PS must be 2-D")
    n, cols = PS.shape
    k_total = (cols - 1) if k_total is None else int(k_total)
    if rule.max_items > k_total:
        raise ValueError(f"max_items={rule.max_items} exceeds trajectory {k_total}")
    limit = min(rule.max_items, k_total)

    pred = (PS[:, limit] >= rule.thr).astype(np.int8)
    cost = np.full(n, limit, dtype=np.int16)
    reason = np.full(n, REASON_BUDGET, dtype=np.int8)

    if rule.early_stop_enabled and limit > 0:
        hit = np.zeros((n, cols), dtype=bool)
        if rule.allow_positive:
            hit |= PS >= rule.hi
        if rule.allow_negative:
            hit |= PS <= rule.lo
        if rule.min_items > 0:
            hit[:, : min(rule.min_items, cols)] = False
        hit[:, limit:] = False
        stopped = hit.any(axis=1)
        first = np.where(stopped, hit.argmax(axis=1), limit)
        idx = np.arange(n)
        is_pos = PS[idx, first] >= rule.hi
        is_pos = np.where(rule.allow_positive, is_pos, False)
        cost = np.where(stopped, first, limit).astype(np.int16)
        pred = np.where(stopped, is_pos.astype(np.int8), pred)
        reason = np.where(
            stopped,
            np.where(is_pos, REASON_EARLY_POSITIVE, REASON_EARLY_NEGATIVE),
            REASON_BUDGET,
        ).astype(np.int8)

    early_neg = (reason == REASON_EARLY_NEGATIVE)
    return {"cost": cost, "pred": pred, "reason": reason, "early_negative": early_neg}


def generate_trajectories(
    model,
    X: np.ndarray,
    strategy: str,
    kmax: int,
    plan: np.ndarray | None = None,
    selector=None,
    verbose: bool = False,
) -> dict[str, np.ndarray]:
    """按策略生成概率轨迹。

    返回 dict：
      PS    (n, kmax+1) 每步之后的阳性概率
      items (n, kmax)   每步所问题目（0-based）
    """
    X = np.asarray(X)
    n = X.shape[0]
    if X.shape[1] != N_ITEMS:
        raise ValueError("X must have 90 columns")
    Z = np.full((n, N_ITEMS), np.nan, dtype=float)
    asked = np.zeros((n, N_ITEMS), dtype=bool)
    PS = np.full((n, kmax + 1), np.nan, dtype=float)
    items = np.full((n, kmax), -1, dtype=np.int16)
    rows = np.arange(n)

    PS[:, 0] = model.predict_masked(Z)
    for k in range(kmax):
        if strategy == "eig_dynamic":
            nxt = selector.select(model, Z, asked, PS[:, k])
        else:
            if plan is None:
                raise ValueError(f"strategy {strategy} requires a plan")
            nxt = plan[:, k].astype(np.int16)
        if np.any(nxt < 0):
            raise RuntimeError("selection returned an invalid item")
        clash = asked[rows, nxt]
        if clash.any():
            raise RuntimeError("policy asked an already-answered item")
        items[:, k] = nxt
        Z[rows, nxt] = X[rows, nxt].astype(float)
        asked[rows, nxt] = True
        PS[:, k + 1] = model.predict_masked(Z)
        if verbose and (k + 1) % 10 == 0:
            print(f"    step {k + 1}/{kmax}", flush=True)
    return {"PS": PS, "items": items}


def continue_from_state(
    model,
    X: np.ndarray,
    rows: np.ndarray,
    items: np.ndarray,
    cost: np.ndarray,
    selector,
    kmax: int,
    hi: float,
    thr: float,
) -> dict[str, np.ndarray]:
    """提前停止反事实：从停止状态继续提问（只关闭提前判阴）。

    仅对 `rows` 指定的样本运行。返回：
      extra_items   为把预测翻正所需额外题量（未翻正记为 NaN）
      flipped       是否翻正
      p_final       继续到 kmax 后的概率
      first_pos_at  首次 p >= hi 时的已答题量（无则 -1）
      items_after   (m, kmax) 继续提问的题目编号（-1 表示未问）
    """
    X = np.asarray(X)
    m = len(rows)
    Z = np.full((m, N_ITEMS), np.nan, dtype=float)
    asked = np.zeros((m, N_ITEMS), dtype=bool)
    for i, r in enumerate(rows):
        c = int(cost[r])
        for k in range(c):
            j = int(items[r, k])
            Z[i, j] = float(X[r, j])
            asked[i, j] = True
    p = model.predict_masked(Z)
    first_pos_at = np.where(p >= hi, cost[rows].astype(int), -1)
    items_after = np.full((m, kmax), -1, dtype=np.int16)
    extra = np.full(m, np.nan)

    for step in range(kmax):
        need = (first_pos_at < 0)
        if not need.any():
            break
        sub = np.where(need)[0]
        nxt = selector.select(
            model, Z[sub], asked[sub], p[sub]
        )
        for pos, i in enumerate(sub):
            j = int(nxt[pos])
            Z[i, j] = float(X[rows[i], j])
            asked[i, j] = True
            items_after[i, step] = j
        p[sub] = model.predict_masked(Z[sub])
        newly = sub[p[sub] >= hi]
        for i in newly:
            first_pos_at[i] = int(asked[i].sum())
    flipped = first_pos_at >= 0
    extra = np.where(flipped, first_pos_at - cost[rows].astype(int), np.nan)
    return {
        "flipped": flipped,
        "extra_items": extra,
        "p_final": p,
        "first_pos_at": first_pos_at,
        "items_after": items_after,
        "pred_final": (p >= thr).astype(np.int8),
    }


# --------------------------------------------------------------------------
# 停止规则选择（只用验证集）
# --------------------------------------------------------------------------
def select_stop_rule(
    PS_va: np.ndarray,
    y_va: np.ndarray,
    budget: int,
    recall_target: float,
    spec_floor: float,
    hi_grid,
    lo_grid,
    thr_grid,
    min_items_grid,
    mode: str = "S3",
) -> dict:
    """在验证集上选择停止规则。

    目标（预先声明的字典序）：
      1. 满足 recall >= target 且 specificity >= floor 的配置中，平均题量最小；
      2. 若无可行配置，则最小化 (target - recall) 的正部，再看题量；
      3. 并列时取更保守的 hi（更大）与更小的 lo（更大），最后按网格顺序。
    返回 dict（含 feasible 标志与全部指标）。
    """
    from .metrics import binary_metrics

    y_va = np.asarray(y_va).astype(int)
    candidates = []
    for min_items in min_items_grid:
        for hi in hi_grid:
            for lo in lo_grid:
                if lo >= hi:
                    continue
                for thr in thr_grid:
                    rule = StopRule(
                        mode=mode, max_items=budget, hi=hi, lo=lo, thr=thr, min_items=min_items
                    )
                    out = apply_stop(PS_va, rule, k_total=budget)
                    m = binary_metrics(y_va, out["pred"])
                    shortfall = max(0.0, recall_target - m["sensitivity"])
                    feasible = (m["sensitivity"] >= recall_target) and (
                        m["specificity"] >= spec_floor
                    )
                    candidates.append(
                        {
                            "mode": mode,
                            "max_items": budget,
                            "hi": hi,
                            "lo": lo,
                            "thr": thr,
                            "min_items": min_items,
                            "feasible": bool(feasible),
                            "recall": m["sensitivity"],
                            "specificity": m["specificity"],
                            "balanced_accuracy": m["balanced_accuracy"],
                            "cost_mean": float(out["cost"].mean()),
                            "shortfall": shortfall,
                        }
                    )
    feas = [c for c in candidates if c["feasible"]]
    if feas:
        best = min(feas, key=lambda c: (c["cost_mean"], -c["recall"], c["min_items"], -c["hi"]))
    else:
        best = min(
            candidates,
            key=lambda c: (round(c["shortfall"], 6), c["cost_mean"], -c["specificity"]),
        )
    best = dict(best)
    best["n_candidates"] = len(candidates)
    best["n_feasible"] = len(feas)
    return best
