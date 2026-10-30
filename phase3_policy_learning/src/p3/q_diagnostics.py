"""q(k|s,j) 的多类诊断：随机 mask 探针 + 可手算指标 + 与 fit 边际的配对差。

口径（对应审查 `REVIEW_f1a462d_NEXT_SCOPE.md` B 节）：

- 探针按已答题数 n ∈ {0,1,5,10,20,40} 分层，每位 inner 受测者每个 n 一个目标题；
- 目标题与已答子集只由 (seed, 行号, n) 决定，不看标签、也不看目标题的真实取值，
  目标值只在评分时读取；
- ``q`` 与 ``基线`` 在同一受测者、同一目标上配对比较，基线是 fit 分区的无条件边际；
- 相关性只在随机 mask 路径上评估（``scope="random_mask"``），策略路径需另行标注，
  不能把「选出来的好题」当成与选题器无关的检查。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .assoc import TrainAnswers
from .constants import N_VALUES, UNANSWERED
from .state import VisibleState


Q_N_VALUES = (0, 1, 5, 10, 20, 40)
_EPS = 1e-12
RELIABILITY_BINS = 10
RARE_MARGINAL = 0.10
SCOPE_RANDOM_MASK = "random_mask"
SCOPE_POLICY_PATH = "policy_path"


@dataclass(frozen=True)
class QProbe:
    n_answered: int
    subject: int
    target_item: int
    answered_items: tuple[int, ...]
    answered_values: tuple[int, ...]


def _probe_seed(seed: int, subject: int, n_answered: int) -> int:
    return (int(seed) * 1_000_003 + int(subject) * 9_176 + int(n_answered) * 131) % (2**63 - 1)


def probe_states(
    X_inner,
    *,
    seed: int,
    n_values: tuple[int, ...] = Q_N_VALUES,
    max_subjects: int | None = None,
) -> tuple[QProbe, ...]:
    """按 (受测者, n) 生成确定性探针；选择过程不读标签，也不读目标题取值。"""
    arr = np.asarray(X_inner)
    if arr.ndim != 2:
        raise ValueError("X_inner must be a 2-D matrix")
    n_rows, n_items = arr.shape
    if max_subjects is not None:
        n_rows = min(n_rows, int(max_subjects))

    probes: list[QProbe] = []
    for subject in range(n_rows):
        for n_answered in n_values:
            n_answered = int(n_answered)
            if n_answered < 0 or n_answered > n_items - 1:
                continue
            rng = np.random.default_rng(_probe_seed(seed, subject, n_answered))
            target = int(rng.integers(0, n_items))
            pool = [i for i in range(n_items) if i != target]
            picked = rng.permutation(len(pool))[:n_answered]
            items = tuple(sorted(pool[int(i)] + 1 for i in picked))
            probes.append(
                QProbe(
                    n_answered=n_answered,
                    subject=subject,
                    target_item=target + 1,
                    answered_items=items,
                    answered_values=tuple(int(arr[subject, item - 1]) for item in items),
                )
            )
    return tuple(probes)


def state_of_probe(probe: QProbe, n_items: int | None = None) -> VisibleState:
    size = int(n_items if n_items is not None else max(probe.answered_items + (probe.target_item,)))
    mask = [0] * size
    values = [UNANSWERED] * size
    for item, value in zip(probe.answered_items, probe.answered_values):
        mask[item - 1] = 1
        values[item - 1] = int(value)
    return VisibleState(mask=tuple(mask), values=tuple(values), n_answered=sum(mask))


def _onehot(value: int) -> np.ndarray:
    out = np.zeros(N_VALUES, dtype=np.float64)
    out[int(value)] = 1.0
    return out


def _log_loss(q: np.ndarray, value: int) -> float:
    return float(-np.log(max(float(q[int(value)]), _EPS)))


def _brier(q: np.ndarray, value: int) -> float:
    diff = np.asarray(q, dtype=np.float64) - _onehot(value)
    return float(np.sum(diff * diff))


def _summarise(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n": 0,
            "log_loss": None,
            "brier": None,
            "baseline_log_loss": None,
            "baseline_brier": None,
            "paired_log_loss_delta": None,
            "paired_brier_delta": None,
        }
    log_loss = float(np.mean([row["log_loss"] for row in rows]))
    brier = float(np.mean([row["brier"] for row in rows]))
    base_log = float(np.mean([row["baseline_log_loss"] for row in rows]))
    base_brier = float(np.mean([row["baseline_brier"] for row in rows]))
    return {
        "n": len(rows),
        "log_loss": log_loss,
        "brier": brier,
        "baseline_log_loss": base_log,
        "baseline_brier": base_brier,
        "paired_log_loss_delta": log_loss - base_log,
        "paired_brier_delta": brier - base_brier,
    }


def _reliability(rows: list[dict]) -> list[dict]:
    edges = np.linspace(0.0, 1.0, RELIABILITY_BINS + 1)
    out = []
    for index in range(RELIABILITY_BINS):
        lo, hi = float(edges[index]), float(edges[index + 1])
        if index == RELIABILITY_BINS - 1:
            members = [row for row in rows if lo <= row["confidence"] <= hi]
        else:
            members = [row for row in rows if lo <= row["confidence"] < hi]
        out.append(
            {
                "bin": index,
                "left": lo,
                "right": hi,
                "n": len(members),
                "mean_confidence": (
                    float(np.mean([row["confidence"] for row in members])) if members else None
                ),
                "accuracy": (
                    float(np.mean([row["correct"] for row in members])) if members else None
                ),
            }
        )
    return out


def score_probes(
    probes,
    tables: TrainAnswers,
    X_inner,
    *,
    scope: str = SCOPE_RANDOM_MASK,
) -> dict:
    """逐探针算多类 log loss / Brier，并与 fit 边际配对比较。"""
    arr = np.asarray(X_inner)
    if arr.ndim != 2:
        raise ValueError("X_inner must be a 2-D matrix")
    marginal = tables.marginal()
    rows: list[dict] = []
    for probe in probes:
        target = int(probe.target_item) - 1
        truth = int(arr[probe.subject, target])
        state = state_of_probe(probe, n_items=arr.shape[1])
        q = tables.q_for(state, target)
        base = marginal[target]
        rows.append(
            {
                "n_answered": int(probe.n_answered),
                "subject": int(probe.subject),
                "target_item": int(probe.target_item),
                "truth": truth,
                "q": q,
                "log_loss": _log_loss(q, truth),
                "brier": _brier(q, truth),
                "baseline_log_loss": _log_loss(base, truth),
                "baseline_brier": _brier(base, truth),
                "confidence": float(np.max(q)),
                "correct": int(int(np.argmax(q)) == truth),
                "rare": bool(float(base[truth]) < RARE_MARGINAL),
            }
        )

    def layer(predicate) -> list[dict]:
        return [row for row in rows if predicate(row)]

    by_n = {
        int(n): _summarise(layer(lambda row, n=n: row["n_answered"] == n))
        for n in sorted({row["n_answered"] for row in rows})
    }
    by_target = {
        int(item): _summarise(layer(lambda row, item=item: row["target_item"] == item))
        for item in sorted({row["target_item"] for row in rows})
    }
    overall = _summarise(rows)
    overall.update(
        {
            "n_unique_states": len(
                {(probe.answered_items, probe.answered_values) for probe in probes}
            ),
            "n_subjects": len({int(probe.subject) for probe in probes}),
            "independent_units": "subject",
        }
    )
    return {
        "scope": scope,
        "item_counts": sorted({row["n_answered"] for row in rows}),
        "overall": overall,
        "by_n": by_n,
        "by_target": by_target,
        "by_rarity": {
            "rare": _summarise(layer(lambda row: row["rare"])),
            "common": _summarise(layer(lambda row: not row["rare"])),
        },
        "reliability": _reliability(rows),
        "probes": rows,
    }


__all__ = [
    "Q_N_VALUES",
    "QProbe",
    "SCOPE_POLICY_PATH",
    "SCOPE_RANDOM_MASK",
    "probe_states",
    "score_probes",
    "state_of_probe",
]
