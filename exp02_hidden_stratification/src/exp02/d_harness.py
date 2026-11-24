"""EXP-02D/E 共用的实验脚手架：模型构造、策略注册表、轨迹缓存、指标计算。

三个刻意的设计（都是 captain 提醒过的坑）
----------------------------------------
1. **亚组召回自己算，不依赖 `evaluate.worst_group_recall` 的默认门槛**：
   本模块的 `eval_at()` 显式返回每个亚组的 `positives`，并只在
   `positives >= config.MIN_N_INFER` 的主要亚组里取"最差"；同时返回
   `worst_group` / `n_groups_used` / 被排除的组名单。G5(58)/G6(75)/G2(15) 这类小组
   不会主导这根轴。
2. **聚类 bootstrap 前强制校验长度**：`clusters` 必须与 `y`/`pred` 等长同序，
   否则直接抛错（`cluster_bootstrap_*` 本身不校验，会静默用部分样本算 CI）。
3. **配对检验不只报 p**：`paired_compare()` 同时给聚类 CI 与 `mcnemar_exact`。

轨迹缓存
--------
逐人轨迹（题号/作答/概率）写到 `exp02_hidden_stratification/private/runs/*.npz`
（`config.assert_private_path` 硬闸），键包含 split / 行数 / 策略描述 / k_max / 前缀，
避免不同配置互相污染。聚合结果才写进 `outputs/<d|e>/`。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from . import config as C
from . import d_planning as DP
from . import data as D
from . import evaluate as V
from . import policies as P
from . import probe as Q

RUN_CACHE = C.PRIVATE_DIR / "runs"


# ==========================================================================
# 模型
# ==========================================================================
def build_models(ds, *, seed: int = C.SPLIT_SEED) -> dict[str, Any]:
    """主探针（fit 分区）、解析探针、困难阳性辅助探针。

    训练只用 `fit`（train 内部扣掉 calib）；`calib` 只用于选阈值；`val` 只用于报告。
    """
    fit_ids = D.split_view(ds, "fit")
    pr = Q.MaskedProbe.fit(ds, fit_ids, seed=seed, n_draws=2)
    ap = DP.AnalyticProbe(pr.model, pr.tables, name="main")
    hard = D.hard_positive_mask(ds, "primary")
    model_hard = DP.fit_aux_probe(ds, fit_ids, hard[fit_ids], seed=seed, n_draws=2)
    ap_hard = DP.AnalyticProbe(model_hard, pr.tables, name="hard")
    return {
        "probe": pr,
        "ap": ap,
        "ap_hard": ap_hard,
        "n_fit": int(fit_ids.size),
        "probe_meta": dict(pr.meta),
    }


def calibrate(ap, y) -> dict:
    """Platt 校准只在 calib 上拟合；仅用于诊断概率质量（不改变任何阈值型指标）。"""
    from sklearn.linear_model import LogisticRegression

    p = np.asarray(ap, dtype=float) if not isinstance(ap, np.ndarray) else ap
    y = np.asarray(y, dtype=int)
    eps = 1e-6
    z = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return {"a": float(m.coef_[0][0]), "b": float(m.intercept_[0]), "_model": m}


# ==========================================================================
# 策略注册表
# ==========================================================================
def arm_policies(
    ap: DP.AnalyticProbe,
    ap_hard: DP.AnalyticProbe | None,
    *,
    tau: float,
    lam_fn: float = 5.0,
    lam_fp: float = 1.0,
    gamma: float = 2.0,
    pool: int = 25,
    ds=None,
    include: Sequence[str] | None = None,
    plan3_fanout: tuple[int, int, int] = (4, 4, 1),
) -> dict[str, Any]:
    """构造 EXP-02D/E 用到的策略集合（名字即报告里出现的名字）。"""
    b3, bc3, ib3 = plan3_fanout
    out: dict[str, Any] = {}
    if ds is not None:
        out[C.FIXED_HIGH_VALUE] = P.FixedHighValuePolicy.build(ds)
        out[C.STATIC_GREEDY] = P.StaticGreedyPolicy.build(ds)
        out[C.ORIGINAL_ORDER] = P.OriginalOrderPolicy()
    out[C.RANDOM] = P.RandomPolicy(seed=C.SPLIT_SEED)
    out["one_step_gain"] = DP.make_plan_policy(
        "one_step_gain", ap, horizon=1, objective="gain", pool=pool)
    out["one_step_cost"] = DP.make_plan_policy(
        "one_step_cost", ap, horizon=1, objective="cost", pool=pool,
        tau=tau, lam_fn=lam_fn, lam_fp=lam_fp)
    out["one_step_hardrisk"] = DP.make_plan_policy(
        "one_step_hardrisk", ap, horizon=1, objective="hardrisk", pool=pool,
        tau=tau, lam_fn=lam_fn, lam_fp=lam_fp, gamma=gamma, ap_hard=ap_hard)
    # 视野对照家族：**同一个目标（min(p,1-p)）**，只有 horizon 不同（1 vs 2 vs 3）
    out["plan2"] = DP.make_plan_policy(
        "plan2", ap, horizon=2, objective="gain", pool=pool, beam=6, branch_cand=6,
        inner_beam=2, tau=tau, lam_fn=lam_fn, lam_fp=lam_fp)
    out["plan3"] = DP.make_plan_policy(
        "plan3", ap, horizon=3, objective="gain", pool=pool, beam=b3, branch_cand=bc3,
        inner_beam=ib3, tau=tau, lam_fn=lam_fn, lam_fp=lam_fp)
    out["plan2_hardrisk"] = DP.make_plan_policy(
        "plan2_hardrisk", ap, horizon=2, objective="hardrisk", pool=pool, beam=6,
        branch_cand=6, inner_beam=2, tau=tau, lam_fn=lam_fn, lam_fp=lam_fp,
        gamma=gamma, ap_hard=ap_hard)
    if include is not None:
        out = {k: v for k, v in out.items() if k in include}
    return out


ARM_LABELS_ZH = {
    C.FIXED_HIGH_VALUE: "固定题序 fixed_high_value（train AUC 降序）",
    C.STATIC_GREEDY: "固定题序 static_greedy（train 一次性贪心）",
    C.ORIGINAL_ORDER: "量表原始题序 S1→S90",
    C.RANDOM: "每受试者独立随机题序",
    "one_step_gain": "单步分类收益动态选题（min(p,1−p) 下降最大）",
    "one_step_cost": "单步决策代价动态选题（min(λ_FN p, λ_FP(1-p)) 下降最大，λ=5:1）",
    "one_step_hardrisk": "单步困难风险动态选题（困难阳性加权漏报代价）",
    "plan2": "2 步有限规划（目标同单步分类收益，Beam Search 逐层重条件化）",
    "plan3": "3 步有限规划（目标同单步分类收益，Beam Search 逐层重条件化）",
    "plan2_hardrisk": "2 步有限规划 + 困难风险目标",
}


# ==========================================================================
# 轨迹缓存
# ==========================================================================
def _key(split: str, n: int, desc: dict, k_max: int, prefix: Iterable[int], ids_hash: str) -> str:
    raw = json.dumps(
        {"split": split, "n": n, "policy": desc.get("name"), "kind": desc.get("kind"),
         "algo": desc.get("algo"), "k_max": int(k_max), "prefix": [int(v) for v in prefix],
         "ids": ids_hash,
         "horizon": desc.get("horizon"), "objective": desc.get("objective"),
         "pool": desc.get("pool"), "beam": desc.get("beam"),
         "branch_cand": desc.get("branch_cand"), "inner_beam": desc.get("inner_beam"),
         "seed": desc.get("seed")},
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def run_or_load(
    env,
    ids,
    policy,
    k_max: int,
    *,
    ap: DP.AnalyticProbe,
    ap_hard: DP.AnalyticProbe | None = None,
    split: str | None = None,
    prefix: Iterable[int] = (),
    force: bool = False,
) -> dict[str, Any]:
    """跑（或从 private 缓存读）一条批量轨迹。缓存键含策略描述与受测者哈希。"""
    ids = np.asarray(ids, dtype=np.int64).ravel()
    desc = policy.describe() if hasattr(policy, "describe") else {"name": getattr(policy, "name", "?")}
    split = split or env.split
    ids_hash = hashlib.sha256(ids.tobytes()).hexdigest()[:12]
    key = _key(split, ids.size, desc, k_max, prefix, ids_hash)
    RUN_CACHE.mkdir(parents=True, exist_ok=True)
    path = C.assert_private_path(RUN_CACHE / f"{split}_{desc.get('name','p')}_{key}.npz")
    meta_path = path.with_suffix(".json")
    if path.exists() and not force:
        z = np.load(path, allow_pickle=False)
        out = {k: z[k] for k in z.files}
        out["p"] = out["p"] if out["p"].size else np.zeros((ids.size, k_max + 1))
        out["p_hard"] = out["p_hard"] if out["p_hard"].size else np.zeros((0, 0))
        out["meta"] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return out
    tr = DP.run_trace(env, ids, policy, k_max, ap=ap, ap_hard=ap_hard, prefix_items=prefix)
    np.savez_compressed(
        path,
        ids=tr["ids"], items=tr["items"], answers=tr["answers"], p=tr["p"],
        p_hard=tr["p_hard"], prefix_items=tr["prefix_items"],
    )
    meta = {"policy": desc, "split": split, "k_max": int(k_max),
            "prefix": [int(v) for v in prefix], "n": int(ids.size)}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tr["meta"] = meta
    return tr


# ==========================================================================
# 指标（显式门槛，不依赖默认值）
# ==========================================================================
GROUPS_FOR_TABLE = ("G0", "G2", "G3", "G5", "G6", "G7")


def assert_aligned(*arrays) -> None:
    n = np.asarray(arrays[0]).size
    for a in arrays[1:]:
        if np.asarray(a).size != n:
            raise ValueError(
                f"聚类/标签/预测长度不一致：{np.asarray(a).size} != {n}。"
                "聚类 bootstrap 不会自己发现这个错误。"
            )


def group_table(
    y, pred, group, score=None, *,
    hard_pos=None, near_bound=None,
) -> pd.DataFrame:
    """逐组召回，**显式带 positives 列**；最差主要亚组由 `worst_primary()` 选。"""
    y = np.asarray(y, int).ravel()
    pred = np.asarray(pred, int).ravel()
    group = np.asarray(group, object).ravel()
    assert_aligned(y, pred, group)
    rows = []
    for g in pd.unique(group):
        m = group == g
        if not m.any():
            continue
        yy, pp = y[m], pred[m]
        tp = int(((yy == 1) & (pp == 1)).sum())
        fn = int(((yy == 1) & (pp == 0)).sum())
        tn = int(((yy == 0) & (pp == 0)).sum())
        fp = int(((yy == 0) & (pp == 1)).sum())
        pos, neg = tp + fn, tn + fp
        recall = tp / pos if pos else float("nan")
        rows.append({
            "group": str(g), "N": int(m.sum()), "positives": int(pos),
            "n_fn": int(fn), "n_fp": int(fp),
            "recall": recall, "specificity": tn / neg if neg else float("nan"),
            "gate_recall": V.n_gate(int(pos)),
            "gate_records": V.n_gate(int(m.sum())),
            "eligible_worst": bool(pos >= C.MIN_N_INFER),
            "info_scope": "answered_k",
        })
    df = pd.DataFrame(rows)
    if hard_pos is not None:
        hp = np.asarray(hard_pos, bool).ravel()
        assert_aligned(y, hp)
        sub = hp
        if sub.any():
            tp = int(((y[sub] == 1) & (pred[sub] == 1)).sum())
            pos = int((y[sub] == 1).sum())
            df.attrs["hard_positive"] = {
                "n": int(sub.sum()), "positives": int(pos),
                "recall": tp / pos if pos else float("nan"),
                "missing": int(pos - tp), "gate": V.n_gate(int(pos)),
            }
    if near_bound is not None:
        nb = np.asarray(near_bound, bool).ravel()
        assert_aligned(y, nb)
        if nb.any():
            tp = int(((y[nb] == 1) & (pred[nb] == 1)).sum())
            pos = int((y[nb] == 1).sum())
            df.attrs["near_boundary"] = {
                "n": int(nb.sum()), "positives": int(pos),
                "recall": tp / pos if pos else float("nan"),
                "missing": int(pos - tp), "gate": V.n_gate(int(pos)),
            }
    return df


def worst_primary(df: pd.DataFrame, groups=C.PRIMARY_GROUPS, min_n: int = C.MIN_N_INFER) -> dict:
    """最差主要亚组召回：**显式**用 positives 列与 min_n，缺列直接报错（不静默失效）。"""
    if "positives" not in df.columns:
        raise ValueError("group_table 结果缺少 positives 列，最差亚组门槛会失效")
    sub = df[df["group"].isin(tuple(groups))].copy()
    eligible = sub[sub["positives"] >= min_n]
    excluded = sub[sub["positives"] < min_n]
    if eligible.empty:
        return {"worst_recall": float("nan"), "worst_group": None,
                "n_groups_used": 0, "min_n": int(min_n),
                "excluded_groups": excluded["group"].tolist()}
    i = eligible["recall"].astype(float).idxmin()
    return {
        "worst_recall": float(eligible.loc[i, "recall"]),
        "worst_group": str(eligible.loc[i, "group"]),
        "n_groups_used": int(len(eligible)),
        "min_n": int(min_n),
        "excluded_groups": excluded["group"].tolist(),
    }


def eval_at(
    trace: dict[str, Any],
    ds,
    k: int,
    tau: float,
    *,
    strata=None,
) -> dict[str, Any]:
    """在第 k 步（已答 k 题）的判定与全部指标。标签只从 `ds` 事后取。"""
    ids = np.asarray(trace["ids"], dtype=np.int64)
    p = np.asarray(trace["p"], dtype=float)[:, k]
    y = ds.y[ids]
    pred = (p >= tau).astype(int)
    m = V.binary_metrics(y, pred=pred, score=p)
    grp = ds.group_name[ids]
    hard = D.hard_positive_mask(ds, "primary")[ids]
    near = D.hard_positive_mask(ds, "near_boundary", strata)[ids] if strata is not None else None
    tab = group_table(y, pred, grp, hard_pos=hard, near_bound=near)
    worst = worst_primary(tab)
    out = {
        "k": int(k), "tau": float(tau), "n": int(ids.size),
        "recall": float(m["recall"]), "specificity": float(m["specificity"]),
        "ppv": float(m["ppv"]), "auc": float(m["auc"]), "pr_auc": float(m["pr_auc"]),
        "n_fn": int(m["fn"]), "n_fp": int(m["fp"]),
        "g3_recall": float(_group_recall(tab, "G3")),
        "g7_recall": float(_group_recall(tab, "G7")),
        "g3_missing": int(_group_missing(tab, "G3")),
        "worst_recall": float(worst["worst_recall"]),
        "worst_group": worst["worst_group"],
        "n_groups_used": int(worst["n_groups_used"]),
        "excluded_from_worst": "|".join(worst["excluded_groups"]),
        "hard_recall": float(tab.attrs.get("hard_positive", {}).get("recall", np.nan)),
        "hard_missing": int(tab.attrs.get("hard_positive", {}).get("missing", -1)),
        "near_recall": float(tab.attrs.get("near_boundary", {}).get("recall", np.nan)),
        "near_missing": int(tab.attrs.get("near_boundary", {}).get("missing", -1)),
        "mean_p": float(np.mean(p)),
    }
    out["_table"] = tab
    out["_y"] = y
    out["_pred"] = pred
    out["_p"] = p
    return out


def _group_recall(tab: pd.DataFrame, g: str) -> float:
    row = tab[tab["group"] == g]
    return float(row["recall"].iloc[0]) if len(row) else float("nan")


def _group_missing(tab: pd.DataFrame, g: str) -> int:
    row = tab[tab["group"] == g]
    return int(row["n_fn"].iloc[0]) if len(row) else -1


def paired_compare_auc(
    clusters, y, score_a, score_b, *, reps: int = C.BOOTSTRAP_REPS, seed: int = C.BOOTSTRAP_SEED,
) -> dict:
    """AUC 的**配对**聚类 bootstrap（阈值无关；避免"同特异度"转移误差污染判别力比较）。"""
    from sklearn.metrics import roc_auc_score

    from exp01.stats import cluster_bootstrap_indices

    y = np.asarray(y, int).ravel()
    sa = np.asarray(score_a, float).ravel()
    sb = np.asarray(score_b, float).ravel()
    assert_aligned(clusters, y, sa, sb)
    rng = np.random.default_rng(seed)

    def _stat(idx):
        if np.unique(y[idx]).size < 2:
            return np.nan
        return float(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))

    vals = np.asarray([v for v in (_stat(i) for i in cluster_bootstrap_indices(
        np.asarray(clusters), rng, reps)) if np.isfinite(v)], dtype=float)
    point = _stat(np.arange(y.size))
    if vals.size < 20:
        return {"point": point, "lo": np.nan, "hi": np.nan, "n_boot": int(vals.size)}
    lo, hi = np.percentile(vals, [100 * 0.025, 100 * 0.975])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot": int(vals.size)}


def paired_compare(
    clusters, y, pred_a, pred_b,
    *, metric: str = "recall", reps: int = C.BOOTSTRAP_REPS, seed: int = C.BOOTSTRAP_SEED,
) -> dict:
    """配对比较：聚类 bootstrap CI + McNemar 精确检验。

    `p_value_recommended`（= McNemar 精确 p）才是正式 p 值；`p_boot_descriptive`
    是"重抽样分布跨零比例×2"的描述量（分布不跨零时恰为 0），不得当 p 值写"极显著"。
    """
    assert_aligned(clusters, y, pred_a, pred_b)
    boot = V.cluster_bootstrap_paired(clusters, y, pred_a, pred_b, metric=metric,
                                      reps=reps, seed=seed)
    mc = V.mcnemar_exact(y, pred_a, pred_b)
    return {
        "diff": float(boot["point"]), "ci_low": float(boot["lo"]), "ci_high": float(boot["hi"]),
        "p_value_recommended": float(mc["p_value"]),
        "p_mcnemar": float(mc["p_value"]),
        "p_boot_descriptive": float(boot.get("p_boot_descriptive", np.nan)),
        "mcnemar_b": int(mc["b"]), "mcnemar_c": int(mc["c"]), "n_boot": int(boot.get("n_boot", 0)),
        "n_clusters": int(boot.get("n_clusters", np.nan)),
        "metric": metric,
    }


def threshold_at_specificity(y_cal, score_cal, target: float) -> dict:
    return V.threshold_for_specificity(np.asarray(y_cal, int), np.asarray(score_cal, float), target)


def write_csv(df: pd.DataFrame, path: Path, *, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


# ==========================================================================
# 出表规范（OUTPUT_CONVENTIONS.md v1）
# ==========================================================================
def _safe_int_col(series):
    """整列都是整数就转 Int64，否则保留 float（不静默截断）。"""
    s = pd.to_numeric(series, errors="coerce")
    fin = np.isfinite(s.to_numpy(dtype=float))
    if fin.all() and np.all(np.equal(np.mod(s.to_numpy(dtype=float), 1), 0)):
        return s.astype("Int64")
    return s.astype(float)


def _gate(v) -> str:
    """NaN 安全的样本量门槛标签（缺值时返回 unknown，不静默当达标）。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "unknown"
    if not np.isfinite(f):
        return "unknown"
    return V.n_gate(int(f))


def add_conventions(
    df: pd.DataFrame,
    *,
    method_col: str = "arm",
    k_col: str = "k",
    subset: str = "all",
) -> pd.DataFrame:
    """补齐规范要求的标准列名（不改数值）：method / K / subset / N / gate_*。"""
    out = df.copy()
    if "method" not in out.columns and method_col in out.columns:
        out["method"] = out[method_col].astype(str)
    if "K" not in out.columns and k_col in out.columns:
        out["K"] = _safe_int_col(out[k_col])
    if "subset" not in out.columns:
        out["subset"] = subset
    if "N" not in out.columns and "n" in out.columns:
        out["N"] = _safe_int_col(out["n"])
    if "positives" not in out.columns and "N" in out.columns and "recall" in out.columns:
        raise ValueError("缺 positives 列：亚组门槛会失效，请显式带上")
    if "gate_recall" not in out.columns and "positives" in out.columns:
        out["gate_recall"] = [_gate(v) for v in out["positives"]]
    if "gate_records" not in out.columns and "N" in out.columns:
        out["gate_records"] = [_gate(v) for v in out["N"]]
    if "info_scope" not in out.columns:
        out["info_scope"] = "answered_k"
    return out


def check_table(df: pd.DataFrame, kind: str, path: str) -> None:
    """出表前自检（OUTPUT_CONVENTIONS.md 第 4 节）。kind: metric/subgroup/paired/workpoint."""
    need = {"metric": ["info_scope", "recall"],
            "subgroup": ["group", "N", "positives", "recall"],
            "paired": ["point", "lo", "hi", "p_value_recommended", "info_scope"],
            "workpoint": ["threshold_from_calib", "degenerate", "info_scope"]}[kind]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise AssertionError(f"{path}: 缺列 {miss}")
    if "p_two_sided" in df.columns:
        raise AssertionError(f"{path}: 用了已删除的 p_two_sided")
    if {"record_id", "pattern_hash"} & set(df.columns):
        raise AssertionError(f"{path}: 含逐人字段")
    if "gate" in df.columns:
        raise AssertionError(f"{path}: 不要用裸 gate，请改 gate_recall / gate_records")
    if "info_scope" in df.columns and (df["info_scope"] == "full90").any():
        raise AssertionError(f"{path}: full90 行必须单独出表")
    V.require_scope_column(df)
    print(f"[ok] {path}: {len(df)} 行")


def write_checked(df: pd.DataFrame, path: Path, kind: str, **conv) -> Path:
    out = add_conventions(df, **conv)
    check_table(out, kind, str(path.name))
    return write_csv(out, path)

# ==========================================================================
# 停止规则（EXP-02E）：在**概率轨迹**上事后施加，不重跑选题
# ==========================================================================
def stop_index(p_trace, tau: float, delta: float, k_min: int, k_max: int) -> np.ndarray:
    """返回每行停止时的已答题量 k（k 题已答，判定用 p_trace[:, k]）。

    规则（预注册）：k_stop = min{ k >= k_min : p_k <= tau-delta 或 p_k >= tau+delta }，
    若不存在则 k_stop = k_max（k_max=90 即回退完整答卷）。
    """
    p = np.asarray(p_trace, dtype=float)
    n, L = p.shape
    kk = np.arange(L)[None, :]
    big = L + 1
    conf = (p <= (tau - delta)) | (p >= (tau + delta))
    idx = np.where(conf & (kk >= int(k_min)), kk, big).min(axis=1)
    return np.minimum(idx, int(k_max)).astype(np.int64)


def stop_metrics(p_trace, stop, tau: float, y) -> dict:
    """在给定停止位置上算 recall / specificity / 平均题量与题量分位。"""
    p = np.asarray(p_trace, dtype=float)
    stop = np.asarray(stop, dtype=np.int64)
    y = np.asarray(y, int).ravel()
    p_stop = p[np.arange(stop.size), stop]
    pred = (p_stop >= tau).astype(int)
    pos, neg = y == 1, y == 0
    return {
        "recall": float(pred[pos].mean()) if pos.any() else float("nan"),
        "specificity": float(1.0 - pred[neg].mean()) if neg.any() else float("nan"),
        "mean_items": float(stop.mean()),
        "median_items": float(np.median(stop)),
        "p90_items": float(np.percentile(stop, 90)),
        "p95_items": float(np.percentile(stop, 95)),
        "share_at_kmax": float("nan"),          # 由调用方按 k_max 填
        "_pred": pred, "_p_stop": p_stop,
    }