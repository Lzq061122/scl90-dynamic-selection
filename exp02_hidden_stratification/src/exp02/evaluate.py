"""评价层：分组指标、特异度约束、聚类 bootstrap、配对检验、BH-FDR。

纪律（对应规范 0.4 / 2.7 / 2.9）
--------------------------------
1. **效应量 + CI 优先**，不只报 p 值。
2. **聚类 bootstrap 按 `pattern_hash`**：同一份答卷的多条记录不是独立受测者。
   记录级 i.i.d. 抽样会把 CI 做窄（EXP-01 的实测约 40 倍），本模块只提供聚类版本。
3. **同特异度比较**：任何"A 召回高"的主张都必须在同特异度（或 `config.SPEC_MATCH_TOL`
   容差内）下给出，否则视为靠判阳倾向刷出来的。
4. **样本量门槛**：`n>=300` 推断 / `80<=n<300` 仅探索 / `n<80` 只报计数（`n_gate`）。
5. 零事件策略（如"零挽回"）不得人为设分母造单位成本指标——`safe_ratio` 在分母为 0
   时返回 NaN 而不是 0 或 inf。
6. **`info_scope` 显式化（r-seq C10a）**：同一批 y 下"仅已答 K 题"与"完整 90 题"的
   分数给出**不同** AUC（实测 0.6321 vs 0.8580），只看字段无法区分。所有指标函数都带
   `info_scope`（默认 `"answered_k"`）；声明 `"full90"` 时返回 `usable_for_deployment=False`
   与告警文案，汇总表必须按 `info_scope` 列分开（`split_by_scope`）。
7. **长度一律显式校验（r-seq C10b）**：`clusters` / `y` / `pred` 长度不等直接报错，
   不允许"点估计用全部记录、CI 只用部分记录"这种静默混用。
8. **样本量门槛不静默降级（r-seq C3c）**：`worst_group_recall` 缺 `positives` 列时抛错；
   要跳过门槛必须显式 `min_n=None`，并在返回值登记 `gate_applied=False`。

门槛口径（r-seq C9d，统一文案）
------------------------------
- **召回门槛按阳性数**：`gate_recall = n_gate(阳性数)`。`worst_group_recall` 的 `min_n`
  与 `group_metrics` 的 `tests_reliable` 都是这一口径。
- **AUC / 特异度门槛按记录数**：`gate_records = n_gate(记录数)`。
- 兼容字段 `gate` **恒为召回口径**（= `gate_recall`）；AUC/特异度请读 `gate_records`。

p 值口径（r-seq C9e）
---------------------
`cluster_bootstrap_paired` 的 `p_boot_descriptive` 是"重抽样分布跨零比例×2"的
**描述性**量（分布不跨零时恰为 0），**不得单独当 p 值报**。正式逐人配对检验用
`p_mcnemar`（`mcnemar_exact`，同人配对，零假设下有效）。

主要接口
--------
`binary_metrics(y, pred=None, score=None, info_scope="answered_k")` 总体混淆矩阵 + AUC/PR-AUC
`group_metrics(y, pred, group, score=None, info_scope=...)`          逐组召回/特异度/漏报占比
`worst_group_recall(df, ...)`                            最差主要亚组召回（缺 positives 列即报错）
`threshold_for_specificity(y, score, target)`            固定特异度阈值（含 degenerate 标记）
`metrics_at_specificity(y, score, target, threshold=...)` 在给定阈值下评估（自选阈值会告警）
`matched_specificity_compare(...)`                       多方法同特异度对照表
`cluster_bootstrap_metric(clusters, y, pred, ...)`       聚类 bootstrap CI（单方法）
`cluster_bootstrap_paired(clusters, y, pred_a, pred_b)`  聚类 bootstrap 配对差 + McNemar
`mcnemar_exact(y, pred_a, pred_b)`                       逐受测者配对检验
`fdr_table(df, p_col)`                                   BH-FDR 校正
`effective_n(y, group, clusters)`                        有效样本量与门槛判定
`split_by_scope(df)` / `require_scope_column(df)`        强制按 info_scope 分表
"""

from __future__ import annotations

import warnings
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from exp01.stats import bh_fdr, cluster_bootstrap_indices, cliffs_delta, wilson_ci  # noqa: F401

from . import config as C

# --------------------------------------------------------------------------
# info_scope：区分"仅已答 K 题"与"完整 90 题（后验上限）"
# --------------------------------------------------------------------------
INFO_SCOPE_ANSWERED_K = "answered_k"      # 只用已答信息 → 可部署
INFO_SCOPE_FULL90 = "full90"              # 含未答信息 → 后验上限，不可当可部署结果
INFO_SCOPES = (INFO_SCOPE_ANSWERED_K, INFO_SCOPE_FULL90)
_FULL90_WARNING = (
    "info_scope='full90'：分数使用了完整 90 题（含未答信息），这是后验上限，"
    "不得作为可部署性能报告，也不得与 answered_k 结果混在同一列"
)

__all__ = [
    "binary_metrics", "group_metrics", "worst_group_recall", "threshold_for_specificity",
    "metrics_at_specificity", "matched_specificity_compare", "cluster_bootstrap_metric",
    "cluster_bootstrap_paired", "mcnemar_exact", "fdr_table", "effective_n", "n_gate",
    "safe_ratio", "summarize_across_seeds", "bh_fdr", "wilson_ci", "cliffs_delta",
    "INFO_SCOPE_ANSWERED_K", "INFO_SCOPE_FULL90", "INFO_SCOPES",
    "split_by_scope", "require_scope_column", "check_lengths",
]


# ==========================================================================
# 公共校验
# ==========================================================================
def check_lengths(**arrays) -> int:
    """所有输入必须逐行对齐；不等则报错（r-seq C10b）。

    >>> check_lengths(clusters=cl, y=y, pred=pred)
    """
    sizes = {}
    for name, arr in arrays.items():
        if arr is None:
            continue
        sizes[name] = int(np.asarray(arr).size)
    if not sizes:
        raise ValueError("check_lengths 没有收到任何数组")
    uniq = set(sizes.values())
    if len(uniq) > 1:
        detail = ", ".join(f"len({k})={v}" for k, v in sizes.items())
        raise ValueError(f"长度不一致（{detail}）；这些数组必须逐行对齐，拒绝静默混用")
    return uniq.pop()


def _scope_meta(info_scope: str) -> dict:
    if info_scope not in INFO_SCOPES:
        raise ValueError(f"unknown info_scope: {info_scope}（可选 {INFO_SCOPES}）")
    full = info_scope == INFO_SCOPE_FULL90
    return {
        "info_scope": info_scope,
        "usable_for_deployment": not full,
        "info_scope_warning": _FULL90_WARNING if full else "",
    }


def require_scope_column(df: pd.DataFrame, *, allow_single: bool = True) -> pd.DataFrame:
    """汇总表必须带 `info_scope` 列；混了多个 scope 又没分列时报警（C10a）。"""
    if "info_scope" not in df.columns:
        if not allow_single:
            raise KeyError("汇总表缺 info_scope 列：无法区分『仅已答 K 题』与『完整 90 题』")
        warnings.warn("汇总表缺 info_scope 列；请在出表时显式写入（见 evaluate._scope_meta）",
                      UserWarning, stacklevel=2)
        return df
    if df["info_scope"].nunique() > 1:
        raise ValueError("同一张汇总表混了多个 info_scope；请用 split_by_scope 分表后再合并")
    return df


def split_by_scope(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """按 info_scope 拆表（缺列时归到 answered_k 并告警）。"""
    if "info_scope" not in df.columns:
        warnings.warn("缺 info_scope 列，全部按 answered_k 处理", UserWarning, stacklevel=2)
        return {INFO_SCOPE_ANSWERED_K: df}
    return {k: v.reset_index(drop=True) for k, v in df.groupby("info_scope", dropna=False)}


# ==========================================================================
# 基础
# ==========================================================================
def n_gate(n: int) -> str:
    """预声明样本量门槛（规范 0.4 第 4 条）。"""
    if n >= C.MIN_N_INFER:
        return "infer"
    if n >= C.MIN_N_EXPLORE:
        return "explore"
    return "count_only"


def safe_ratio(num: float, den: float) -> float:
    """分母为 0 时返回 NaN——不造"每挽回一人的题量"这种假指标。"""
    den = float(den)
    if den == 0 or not np.isfinite(den):
        return float("nan")
    return float(num) / den


def binary_metrics(
    y,
    pred=None,
    score=None,
    *,
    threshold: float | None = None,
    info_scope: str = INFO_SCOPE_ANSWERED_K,
) -> dict:
    """总体混淆矩阵指标；给 score 时额外报 AUC / **average precision**（字段名 `pr_auc`，
    与 sklearn 口径一致，**不是**梯形 AUPRC，报告里写 AUPRC 时须注明）。

    `info_scope`：`'answered_k'`（默认，只用已答信息，可部署）或 `'full90'`
    （用了完整 90 题 → 后验上限；返回 `usable_for_deployment=False` 与告警文案）。
    """
    y = np.asarray(y).astype(int).ravel()
    out: dict = {
        "n": int(y.size),
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        **_scope_meta(info_scope),
    }
    if score is not None:
        s = np.asarray(score, dtype=float).ravel()
        check_lengths(y=y, score=s)
        if not np.isfinite(s).all():
            raise ValueError(
                "score 含 NaN/Inf：请先在调用方剔除并记录剔除条数"
                "（掩码分数最容易产生 NaN；本模块不猜填充值）"
            )
        if np.unique(y).size == 2:
            out["auc"] = float(roc_auc_score(y, s))
            out["pr_auc"] = float(average_precision_score(y, s))
            out["pr_auc_kind"] = "average_precision"
        else:
            out["auc"] = float("nan")
            out["pr_auc"] = float("nan")
            out["pr_auc_kind"] = "average_precision"
        out["brier"] = float(np.mean((s - y) ** 2))
        if pred is None and threshold is not None:
            pred = (s >= threshold).astype(int)
    if pred is None:
        return out

    p = np.asarray(pred).astype(int).ravel()
    check_lengths(y=y, pred=p)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    pos, neg = tp + fn, tn + fp
    rec = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    lo_r, hi_r = wilson_ci(tp, pos)
    lo_s, hi_s = wilson_ci(tn, neg)
    out.update(
        {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": rec, "sensitivity": rec,
            "specificity": spec,
            "fnr": 1 - rec if pos else float("nan"),
            "fpr": 1 - spec if neg else float("nan"),
            "ppv": tp / (tp + fp) if (tp + fp) else float("nan"),
            "npv": tn / (tn + fn) if (tn + fn) else float("nan"),
            "accuracy": (tp + tn) / y.size if y.size else float("nan"),
            "balanced_accuracy": (rec + spec) / 2 if (pos and neg) else float("nan"),
            "recall_ci_low": lo_r, "recall_ci_high": hi_r,
            "specificity_ci_low": lo_s, "specificity_ci_high": hi_s,
            # 门槛口径（C9d）：召回看阳性数，AUC/特异度看记录数。
            # 裸 `gate` 已**移除**（同名不同义是陷阱；需要兼容的脚本请显式二选一）
            "gate_records": n_gate(int(y.size)),
            "gate_recall": n_gate(pos),
        }
    )
    return out


# ==========================================================================
# 分组
# ==========================================================================
def group_metrics(
    y,
    pred,
    group,
    score=None,
    *,
    extra: dict | None = None,
    min_n: int = C.MIN_N_EXPLORE,
    info_scope: str = INFO_SCOPE_ANSWERED_K,
) -> pd.DataFrame:
    """逐组指标。`share_of_all_fn` = 该组漏报人数 / 全部漏报人数（规范 2.7 必答项）。

    门槛口径（C9d）：`gate_recall` 按阳性数（召回用），`gate_records` 按记录数
    （AUC/特异度用）；兼容字段 `gate` = `gate_recall`。
    """
    y = np.asarray(y).astype(int).ravel()
    pred = np.asarray(pred).astype(int).ravel()
    group = np.asarray(group).astype(object).ravel()
    check_lengths(y=y, pred=pred, group=group, score=None if score is None else np.asarray(score).ravel())
    scope_meta = _scope_meta(info_scope)
    total_fn = int(((y == 1) & (pred == 0)).sum())
    rows = []
    for g in pd.unique(group):
        m = group == g
        yy, pp = y[m], pred[m]
        tp = int(((yy == 1) & (pp == 1)).sum())
        fn = int(((yy == 1) & (pp == 0)).sum())
        fp = int(((yy == 0) & (pp == 1)).sum())
        tn = int(((yy == 0) & (pp == 0)).sum())
        pos, neg = tp + fn, tn + fp
        rec = tp / pos if pos else float("nan")
        spec = tn / neg if neg else float("nan")
        row = {
            "group": g,
            "N": int(m.sum()),
            "positives": pos,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall": rec,
            "fnr": 1 - rec if pos else float("nan"),
            "specificity": spec,
            "share_of_all_fn": fn / total_fn if total_fn else float("nan"),
            "n_fn": fn,
            "gate_recall": n_gate(int(pos)),
            "gate_records": n_gate(int(m.sum())),
            "tests_reliable": bool(pos >= min_n),
            **scope_meta,
        }
        row["recall_ci_low"], row["recall_ci_high"] = wilson_ci(tp, pos)
        if score is not None:
            s = np.asarray(score, dtype=float).ravel()[m]
            row["auc"] = (
                float(roc_auc_score(yy, s)) if pos and neg else float("nan")
            )
            row["pr_auc"] = (
                float(average_precision_score(yy, s)) if pos and neg else float("nan")
            )
        if extra:
            row.update(extra)
        rows.append(row)
    return pd.DataFrame(rows)


def worst_group_recall(
    df: pd.DataFrame,
    groups: Iterable[str] = C.PRIMARY_GROUPS,
    *,
    min_n: int | None = C.MIN_N_INFER,
    group_col: str = "group",
    recall_col: str = "recall",
    positives_col: str = "positives",
) -> dict:
    """最差主要亚组召回（只在小样本门槛达标的主要亚组里取 min）。

    **门槛不会静默失效（r-seq C3c）**：若 `df` 缺 `positives` 列且 `min_n` 不为 None，
    直接抛 `KeyError`。确实想跳过门槛时必须显式传 `min_n=None`，返回值会登记
    `gate_applied=False`，报告里必须写明"未施加样本量门槛"。
    """
    sub = df[df[group_col].isin(tuple(groups))].copy()
    if min_n is None:
        gate_applied = False
    else:
        if positives_col not in sub.columns:
            raise KeyError(
                f"worst_group_recall 需要 '{positives_col}' 列来判断 n>={min_n} 门槛；"
                f"现有列 {list(sub.columns)}。若确实要跳过门槛，请显式传 min_n=None"
                f"并在报告里标注『未施加样本量门槛』"
            )
        gate_applied = True
        sub = sub[sub[positives_col] >= min_n]
    if sub.empty:
        return {
            "worst_recall": float("nan"), "worst_group": None, "n_groups_used": 0,
            "min_n": None if min_n is None else int(min_n),
            "gate_applied": gate_applied,
            "gate_metric": "positives",
            "note": (
                "未施加样本量门槛（min_n=None）" if min_n is None
                else f"没有满足 positives>={min_n} 的主要亚组"
            ),
        }
    i = sub[recall_col].astype(float).idxmin()
    return {
        "worst_recall": float(sub.loc[i, recall_col]),
        "worst_group": str(sub.loc[i, group_col]),
        "n_groups_used": int(len(sub)),
        "groups_used": [str(v) for v in sub[group_col].tolist()],
        "min_n": None if min_n is None else int(min_n),
        "gate_applied": gate_applied,
        "gate_metric": "positives" if gate_applied else "none",
    }


def effective_n(y, group, clusters, *, extra: dict | None = None) -> pd.DataFrame:
    """有效样本量：记录数、阳性数、去重后的答卷模式数（聚类单位）。"""
    y = np.asarray(y).astype(int).ravel()
    group = np.asarray(group).astype(object).ravel()
    clusters = np.asarray(clusters).astype(object).ravel()
    check_lengths(y=y, group=group, clusters=clusters)
    rows = []
    for g in pd.unique(group):
        m = group == g
        rows.append(
            {
                "group": g,
                "n_records": int(m.sum()),
                "n_positive": int(y[m].sum()),
                "n_clusters": int(pd.unique(clusters[m]).size),
                "gate_records": n_gate(int(m.sum())),
                "gate_recall": n_gate(int(y[m].sum())),
            }
        )
    df = pd.DataFrame(rows)
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


# ==========================================================================
# 固定特异度
# ==========================================================================
def threshold_for_specificity(y, score, spec_target: float) -> dict:
    """在**校准分区**上取"满足特异度下限的最小阈值"（阈值越低召回越高）。

    返回 `feasible` 与返回阈值的**真实特异性一致**（r-seq C4d）：
    若只有"全判阴"才能满足约束，返回的阈值确实满足约束 → `feasible=True`，
    同时给出 `degenerate=True` 与 `recall=0`，调用方按 `degenerate` 决定是否采用
    （旧版在这里返回 `feasible=False`，会让下游把这个唯一可行点丢掉）。
    """
    y = np.asarray(y).astype(int).ravel()
    s = np.asarray(score, dtype=float).ravel()
    check_lengths(y=y, score=s)
    if not np.isfinite(s).all():
        raise ValueError("score 含 NaN/Inf，无法确定阈值")
    neg = np.sort(s[y == 0])
    pos = s[y == 1]
    if neg.size == 0:
        raise ValueError("校准分区没有阴性样本，无法约束特异度")
    # 候选阈值 = 观测到的分数 + 一个"全判阴"上限点，使约束在数学上总是可达
    cands = np.append(np.unique(s), np.nextafter(float(s.max()), np.inf))
    spec = np.searchsorted(neg, cands, side="left") / neg.size
    ok = np.where(spec >= spec_target - 1e-12)[0]
    if ok.size == 0:                                    # 理论不可达（spec_target>1）
        raise ValueError(f"spec_target={spec_target} 超出可达范围 [0, 1]")
    j = int(ok[0])
    thr = float(cands[j])
    n_pos_pred = int((pos >= thr).sum()) if pos.size else 0
    recall = float(n_pos_pred / pos.size) if pos.size else float("nan")
    degenerate = bool(pos.size == 0 or n_pos_pred == 0)
    return {
        "threshold": thr,
        "specificity": float(spec[j]),
        "recall": recall,
        "feasible": True,                               # 与 spec[j] 的真实值一致
        "degenerate": degenerate,                       # True = 唯一解是全判阴
        "spec_target": float(spec_target),
        "n_positives": int(pos.size),
        "n_negatives": int(neg.size),
        "note": (
            "degenerate：只有全判阴才能满足特异度约束，recall=0，不可当可用工作点"
            if degenerate else ""
        ),
    }


def metrics_at_specificity(
    y,
    score,
    spec_target: float,
    *,
    threshold: float | None = None,
    info_scope: str = INFO_SCOPE_ANSWERED_K,
) -> dict:
    """在给定阈值下评估；**正式报告必须显式传 calib 阈值**（r-seq C4f）。

    `threshold=None` 会在**被评估的同一批数据**上自选阈值（in-sample），
    特异度约束因此必然"满足"，指标乐观偏倚。此时函数发 `UserWarning`，
    并在返回里标 `threshold_selected_in_sample=True`。
    """
    in_sample = threshold is None
    if in_sample:
        warnings.warn(
            "metrics_at_specificity(threshold=None)：阈值在被评估的同一批数据上自选（in-sample），"
            "特异度约束会被『看着结果挑』式满足；正式报告请传 calib 阈值或用 "
            "matched_specificity_compare",
            UserWarning, stacklevel=2,
        )
        thr_info = threshold_for_specificity(y, score, spec_target)
    else:
        thr_info = {"threshold": float(threshold), "feasible": True, "degenerate": False}
    s = np.asarray(score, dtype=float).ravel()
    out = binary_metrics(y, score=s, info_scope=info_scope)
    pred = (s >= thr_info["threshold"]).astype(int)
    out.update(binary_metrics(y, pred=pred, info_scope=info_scope))
    out.update(
        {
            "spec_target": spec_target,
            "threshold": thr_info["threshold"],
            "feasible": bool(thr_info.get("feasible", True)),
            "degenerate": bool(thr_info.get("degenerate", False)),
            "threshold_selected_in_sample": in_sample,
        }
    )
    return out


def matched_specificity_compare(
    y_cal,
    scores_cal: dict[str, np.ndarray],
    y_eval,
    scores_eval: dict[str, np.ndarray],
    spec_target: float,
    *,
    label: str = "all",
    info_scope: str = INFO_SCOPE_ANSWERED_K,
) -> pd.DataFrame:
    """多方法在**同特异度约束**下的对照表（规范 2.7 的核心约束）。

    阈值只在 calib 上确定，指标只在 eval 上报——避免"看完结果再挑阈值"。
    `info_scope` 原样写进每一行（C10a），score 的用途必须显式声明。
    """
    rows = []
    for name, s_cal in scores_cal.items():
        if name not in scores_eval:
            raise KeyError(f"scores_eval 缺少方法 {name}")
        s_cal = np.asarray(s_cal, dtype=float).ravel()
        s_ev = np.asarray(scores_eval[name], dtype=float).ravel()
        check_lengths(y_cal=y_cal, s_cal=s_cal)
        check_lengths(y_eval=y_eval, s_eval=s_ev)
        thr = threshold_for_specificity(y_cal, s_cal, spec_target)
        m = binary_metrics(y_eval, score=s_ev, info_scope=info_scope)
        m.update(binary_metrics(y_eval, pred=(s_ev >= thr["threshold"]).astype(int),
                                info_scope=info_scope))
        m.update(
            {
                "method": name,
                "subset": label,
                "spec_target": spec_target,
                "threshold_from_calib": thr["threshold"],
                "spec_calib_at_threshold": thr["specificity"],
                "feasible": bool(thr["feasible"]),
                "degenerate": bool(thr["degenerate"]),
                "info_scope": info_scope,
            }
        )
        rows.append(m)
    return pd.DataFrame(rows)


# ==========================================================================
# 聚类 bootstrap 与配对检验
# ==========================================================================
def cluster_bootstrap_metric(
    clusters,
    y,
    pred,
    *,
    metric: str = "recall",
    reps: int = C.BOOTSTRAP_REPS,
    seed: int = C.BOOTSTRAP_SEED,
    alpha: float = C.ALPHA,
    info_scope: str = INFO_SCOPE_ANSWERED_K,
) -> dict:
    """单方法的聚类 bootstrap 百分位 CI（metric ∈ recall/specificity/fnr/balanced_accuracy）。"""
    clusters = np.asarray(clusters)
    y = np.asarray(y).astype(int).ravel()
    pred = np.asarray(pred).astype(int).ravel()
    check_lengths(clusters=clusters, y=y, pred=pred)     # r-seq C10b：不许静默混用

    def _stat(idx):
        yy, pp = y[idx], pred[idx]
        pos = yy == 1
        neg = ~pos
        if metric in ("recall", "fnr", "sensitivity"):
            v = pp[pos].mean() if pos.any() else np.nan
            return float(1 - v if metric == "fnr" else v)
        if metric in ("specificity", "fpr"):
            v = 1.0 - pp[neg].mean() if neg.any() else np.nan
            return float(1 - v if metric == "fpr" else v)
        if metric == "balanced_accuracy":
            r = pp[pos].mean() if pos.any() else np.nan
            s = 1.0 - pp[neg].mean() if neg.any() else np.nan
            return float((r + s) / 2)
        raise ValueError(f"unknown metric: {metric}")

    rng = np.random.default_rng(seed)
    vals = []
    for idx in cluster_bootstrap_indices(np.asarray(clusters), rng, reps):
        try:
            vals.append(_stat(idx))
        except Exception:
            continue
    vals = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    point = _stat(np.arange(y.size))
    if vals.size < 20:
        return {"point": point, "lo": np.nan, "hi": np.nan, "n_boot": int(vals.size),
                "n_clusters": int(pd.unique(np.asarray(clusters)).size), "metric": metric,
                **_scope_meta(info_scope)}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": float(point), "lo": float(lo), "hi": float(hi),
        "n_boot": int(vals.size),
        "n_clusters": int(pd.unique(np.asarray(clusters)).size),
        "metric": metric,
        **_scope_meta(info_scope),
    }


def cluster_bootstrap_paired(
    clusters,
    y,
    pred_a,
    pred_b,
    *,
    metric: str = "recall",
    reps: int = C.BOOTSTRAP_REPS,
    seed: int = C.BOOTSTRAP_SEED,
    alpha: float = C.ALPHA,
    info_scope: str = INFO_SCOPE_ANSWERED_K,
) -> dict:
    """配对差 a−b 的聚类 bootstrap（同一批受测者、同一批重抽样索引）。

    返回值里有两个"p"（r-seq C9e）：
    - `p_boot_descriptive`：重抽样分布跨零比例 ×2，**描述性**量。分布不跨零时恰为 0，
      不能当"极显著"报。
    - `p_mcnemar`：同人配对 McNemar 精确检验的 p（`mcnemar_exact`），零假设下有效。
      **正式报告用这个**；`p_two_sided` 字段已删除，避免被误读。
    """
    clusters = np.asarray(clusters)
    y = np.asarray(y).astype(int).ravel()
    pa = np.asarray(pred_a).astype(int).ravel()
    pb = np.asarray(pred_b).astype(int).ravel()
    check_lengths(clusters=clusters, y=y, pred_a=pa, pred_b=pb)   # r-seq C10b

    def _stat(idx):
        yy, aa, bb = y[idx], pa[idx], pb[idx]
        if metric == "recall":
            m = yy == 1
            if not m.any():
                return np.nan
            return float(aa[m].mean() - bb[m].mean())
        if metric == "specificity":
            m = yy == 0
            if not m.any():
                return np.nan
            return float((1 - aa[m].mean()) - (1 - bb[m].mean()))
        raise ValueError(f"unknown metric: {metric}")

    rng = np.random.default_rng(seed)
    vals = []
    for idx in cluster_bootstrap_indices(clusters, rng, reps):
        v = _stat(idx)
        if np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals, dtype=float)
    point = float(_stat(np.arange(y.size)))
    mc = mcnemar_exact(y, pa, pb)
    base = {
        "point": point,
        "n_boot": int(vals.size),
        "metric": metric,
        "n_clusters": int(pd.unique(clusters).size),
        "p_mcnemar": float(mc["p_value"]),
        "mcnemar_b": int(mc["b"]),
        "mcnemar_c": int(mc["c"]),
        "p_value_recommended": float(mc["p_value"]),
        "p_value_note": (
            "正式 p 值用 p_mcnemar（同人配对精确检验）；p_boot_descriptive 只是"
            "重抽样分布跨零比例，不得单独当 p 值报"
        ),
        **_scope_meta(info_scope),
    }
    if vals.size < 20:
        base.update({"lo": np.nan, "hi": np.nan, "p_boot_descriptive": np.nan,
                     "p_boot_note": "有效重抽样次数 < 20，无法给出区间"})
        return base
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    base.update(
        {
            "lo": float(lo), "hi": float(hi),
            "p_boot_descriptive": float(min(1.0, 2 * min(float((vals <= 0).mean()),
                                                         float((vals >= 0).mean())))),
        }
    )
    return base


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    """逐受测者配对检验（McNemar 精确二项）。同人前后比较的唯一正规做法。"""
    y = np.asarray(y).astype(int).ravel()
    pa = np.asarray(pred_a).astype(int).ravel()
    pb = np.asarray(pred_b).astype(int).ravel()
    check_lengths(y=y, pred_a=pa, pred_b=pb)             # r-seq C10b
    correct_a = pa == y
    correct_b = pb == y
    b = int((correct_a & ~correct_b).sum())      # 只有 A 对
    c = int((~correct_a & correct_b).sum())      # 只有 B 对
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_value": 1.0, "test": "mcnemar_exact"}
    p = float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    return {"b": b, "c": c, "n_discordant": n, "p_value": p, "test": "mcnemar_exact"}


def fdr_table(df: pd.DataFrame, p_col: str = "p_value", q_col: str = "q_value") -> pd.DataFrame:
    """BH-FDR（NaN 不占名额，不污染其他行）。"""
    out = df.copy()
    if p_col not in out.columns:
        return out
    out[q_col] = bh_fdr(out[p_col].to_numpy(dtype=float))
    return out


# ==========================================================================
# 跨种子汇总
# ==========================================================================
def summarize_across_seeds(
    df: pd.DataFrame,
    keys: Iterable[str],
    cols: Iterable[str] = ("recall", "specificity", "auc", "mean_items"),
) -> pd.DataFrame:
    """跨 seed 的均值/最小/最大 + 明细行数（必须同时报"每种子明细"才能核实）。"""
    keys = list(keys)
    cols = [c for c in cols if c in df.columns]
    g = df.groupby(keys, dropna=False)[cols]
    out = g.agg(["mean", "min", "max", "count"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def delta_equivalence(
    diff: float,
    lo: float,
    hi: float,
    delta: float = C.DELTA_MIN_RECALL,
) -> str:
    """预声明 δ 下的三态判断（规范 0.4 第 8 条）。

    - 'superior'  : CI 下界 > +δ
    - 'inferior'  : CI 上界 < −δ
    - 'equivalent': CI 完全落在 (−δ, +δ) 内 → 可以主张"差异小于 δ"
    - 'inconclusive': 其余（证据不足，不得宣称无收益）
    """
    if not np.isfinite([diff, lo, hi]).all():
        return "inconclusive"
    if lo > delta:
        return "superior"
    if hi < -delta:
        return "inferior"
    if lo > -delta and hi < delta:
        return "equivalent"
    return "inconclusive"
