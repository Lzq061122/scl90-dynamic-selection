r"""EXP-02A 第二步：固定题量下的隐性识别缺陷（分析 + 表 + 图）。

规范 2.7 + `OUTPUT_CONVENTIONS.md` v1（列名与 info_scope 强制）。
所有比较都在**同特异度**约束下进行：阈值只在 `calib` 上定，`val` 只用于报告。
CI 一律按 `pattern_hash` 聚类 bootstrap；互斥两组的差用簇水平随机化检验给 p
（不用百分位 bootstrap 的 p，见 r-seq C9e）。

必答项 → 产物
-------------
| 必答 | 产物 |
|---|---|
| G3 是否确实更难 | `a_group_recall.csv` |
| 哪些模式贡献最多漏报 | `a_miss_composition.csv` + `a_miss_by_stratum.csv` |
| 困难是否随 K 消失 | `a_group_curve.csv` + `a_trend_by_budget.csv` |
| 动态选题是否改善 | `a_paired_tests.csv` |
| 差异是否主要来自严重度/边界距离 | `a_severity_controlled.csv` + `a_exact_match_strata.csv` |
| **控制后模式是否仍有额外解释力** | `a_control_models_full90.csv`（ΔAUC 聚类 CI + 置换 p） |
| G3 内部更细的困难群 | `a_g3_substrata.csv` |

运行
----
    python exp02_hidden_stratification\scripts\a_00_run.py
    python exp02_hidden_stratification\scripts\a_01_analyze.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import ab_common as AB  # noqa: E402
from exp02 import config as C  # noqa: E402
from exp02 import evaluate as V  # noqa: E402
from exp02 import viz  # noqa: E402

OUT = C.SUB_DIRS["a"]
SPECS = (AB.PRIMARY_SPEC, AB.SECONDARY_SPEC)
PRIMARY_SPEC = AB.PRIMARY_SPEC
PRIMARY_K = 20
PRIMARY_POLICY = C.STATIC_GREEDY
SUBSTRATE_KS = (10, 20, 40)
MISS_DIMS = ("group", "flip_bin", "severity_quintile", "trigger_factor",
             "n_conditions", "single_vs_multi", "hard_tier")
GROUP_ORDER = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7")
SCOPE = V.INFO_SCOPE_ANSWERED_K
SCOPE_FULL = V.INFO_SCOPE_FULL90


def _levels(series: pd.Series) -> np.ndarray:
    """统一成纯字符串层级（object 列混着 np.nan 时 astype(str) 会留下 float nan）。"""
    def conv(v):
        if v is None or v is pd.NA:
            return "NA"
        if isinstance(v, float) and np.isnan(v):
            return "NA"
        return str(v)
    return series.map(conv).to_numpy(dtype=object)


def method_list():
    out = []
    for policy in AB.POLICIES_A:
        seeds = AB.RANDOM_SEEDS if policy == C.RANDOM else (C.SPLIT_SEED,)
        for seed in seeds:
            out.append((policy, int(seed)))
    return out


def method_label(policy: str, seed: int) -> str:
    return policy if policy != C.RANDOM else f"{policy}_s{seed}"


# ==========================================================================
# 装配
# ==========================================================================
def load_runs():
    runs, missing = {}, []
    for policy, seed in method_list():
        for split in ("calib", "val"):
            tag = AB.run_tag(policy, split, seed, AB.K_MAX)
            try:
                runs[(policy, seed, split)] = AB.load_run(tag)
            except FileNotFoundError:
                missing.append(tag)
    if missing:
        raise SystemExit(f"缺缓存：{missing}\n先跑 a_00_run.py")
    return runs


def build_scores(ctx, runs):
    st_cal = ctx.strata.iloc[ctx.ids["calib"]]
    y_cal = st_cal["y"].to_numpy(int)
    y_val = ctx.strata.iloc[ctx.ids["val"]]["y"].to_numpy(int)
    pc, thr = {}, {}
    for policy, seed in method_list():
        rc, rv = runs[(policy, seed, "calib")], runs[(policy, seed, "val")]
        if not (np.array_equal(rc.ids, ctx.ids["calib"])
                and np.array_equal(rv.ids, ctx.ids["val"])):
            raise AssertionError("缓存行序与分区不一致")
        for k in AB.BUDGETS:
            cal = AB.fit_platt_per_k(y_cal, rc.p, ks=(k,))[k]
            pc[(policy, seed, k)] = dict(
                calib=cal.transform(rc.p[:, k]), val=cal.transform(rv.p[:, k]))
            for spec in SPECS:
                thr[(policy, seed, k, spec)] = V.threshold_for_specificity(
                    y_cal, pc[(policy, seed, k)]["calib"], spec)
    return y_cal, y_val, pc, thr


def pred_at(pc, thr, policy, seed, k, spec=PRIMARY_SPEC):
    return (pc[(policy, seed, k)]["val"] >= thr[(policy, seed, k, spec)]["threshold"]).astype(np.int8)


# ==========================================================================
# 指标 / 分组表
# ==========================================================================
def metric_and_group_tables(ctx, y_val, pc, thr, M):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    group = st["group"].to_numpy(dtype=object)
    pos = y_val == 1
    neg = ~pos
    hard = st["hard_positive"].to_numpy(bool)
    near = st["hard_near_boundary"].to_numpy(bool)
    extra_masks = {"hard_positive": hard, "hard_near_boundary": near,
                   "hard_positive_rest": hard & ~near}
    rows_m, rows_g, rows_c = [], [], []
    keys = [(p, s, k) for (p, s) in method_list() for k in AB.BUDGETS]
    for spec in SPECS:
        preds = np.vstack([pred_at(pc, thr, p, s, k, spec) for (p, s, k) in keys])
        rec_b = AB.boot_rate(M, preds, pos)
        spe_b = 1.0 - AB.boot_rate(M, preds, neg)
        ci_sub = {}
        for g in GROUP_ORDER + tuple(extra_masks):
            m = extra_masks.get(g, (group == g) & pos)
            ci_sub[g] = AB.boot_rate(M, preds, m) if m.any() else None
        for i, (p, s, k) in enumerate(keys):
            pred = preds[i]
            t = thr[(p, s, k, spec)]
            score = pc[(p, s, k)]["val"]
            bm = V.binary_metrics(y_val, pred=pred, score=score, info_scope=SCOPE)
            gm = V.group_metrics(y_val, pred, group, score=score, info_scope=SCOPE)
            wg = AB.worst_group_recall_checked(gm, groups=C.PRIMARY_GROUPS,
                                               min_n=C.MIN_N_INFER)
            lo, hi = AB.ci_percentile(rec_b[i])
            slo, shi = AB.ci_percentile(spe_b[i])
            spec_val = 1 - pred[neg].mean()
            rows_m.append({
                "info_scope": SCOPE, "method": method_label(p, s), "policy": p, "seed": s,
                "K": int(k), "subset": "val",
                "N": bm["n"], "positives": bm["positives"],
                "recall": bm["recall"], "specificity": spec_val,
                "auc": bm.get("auc"), "pr_auc": bm.get("pr_auc"), "brier": bm.get("brier"),
                "mean_p": float(np.mean(score)),
                "gate_recall": bm.get("gate_recall"), "gate_records": bm.get("gate_records"),
                "recall_ci_low": lo, "recall_ci_high": hi,
                "spec_ci_low": slo, "spec_ci_high": shi,
                "fnr": bm["fnr"], "fpr": 1 - spec_val,
                "tp": bm["tp"], "fn": bm["fn"], "fp": bm["fp"], "tn": bm["tn"],
                "spec_target": spec,
                "threshold_from_calib": float(t["threshold"]),
                "spec_calib_at_threshold": float(t["specificity"]),
                "feasible": bool(t["feasible"]),
                "degenerate": bool(t.get("degenerate", False)),
                "spec_eval": spec_val,
                "spec_dev_from_target": spec_val - spec,
                "spec_within_tol": bool(abs(spec_val - spec) <= AB.SPEC_MATCH_TOL),
                "worst_group_recall": wg["worst_recall"], "worst_group": wg["worst_group"],
                "n_groups_used": wg["n_groups_used"],
                # 真正进入 min 的组名（evaluate v1.1.1 的 groups_used）：有这一列，
                # "预声明门槛内只有 G3/G7 可比、最差者恒为 G3" 就能在表内自证。
                "groups_used": wg.get("groups_used", ""),
                "gate_metric_worst_group": wg.get("gate_metric", ""),
                "route": "rule_informed" if p == C.RULE_AWARE_REF else "pure_data",
            })
            # 逐组（直接用 group_metrics 的输出，保证有 positives / gate_recall）
            for _, r in gm.iterrows():
                g = str(r["group"])
                row = dict(r)
                row.update({
                    "info_scope": SCOPE, "method": method_label(p, s), "policy": p,
                    "seed": s, "K": int(k), "subset": "val", "kind":
                        "primary" if g in C.PRIMARY_GROUPS
                        else "exploratory" if g in C.EXPLORATORY_GROUPS else "negative",
                    "spec_target": spec,
                    "recall_ci_low_wilson": row.get("recall_ci_low"),
                    "recall_ci_high_wilson": row.get("recall_ci_high"),
                })
                if ci_sub.get(g) is not None:
                    row["recall_ci_low"], row["recall_ci_high"] = AB.ci_percentile(
                        ci_sub[g][i])
                rows_g.append(row)
                if g in GROUP_ORDER:
                    rows_c.append(dict(row))
            # 困难子群聚合（N = 该子群的全部记录，均阳性）
            for g, m in extra_masks.items():
                if not m.any():
                    continue
                tp = int(pred[m].sum())
                lo2, hi2 = AB.ci_percentile(ci_sub[g][i])
                row = {
                    "info_scope": SCOPE, "method": method_label(p, s), "policy": p,
                    "seed": s, "K": int(k), "subset": "val", "kind": "aggregate",
                    "group": g, "N": int(m.sum()), "positives": int(m.sum()),
                    "tp": tp, "fn": int(m.sum() - tp), "fp": 0, "tn": 0,
                    "recall": tp / m.sum(), "fnr": 1 - tp / m.sum(),
                    "specificity": np.nan, "share_of_all_fn": (m.sum() - tp) / max(1, bm["fn"]),
                    "n_fn": int(m.sum() - tp),
                    "recall_ci_low": lo2, "recall_ci_high": hi2,
                    "gate_recall": AB.gate(int(m.sum())), "gate_records": AB.gate(int(m.sum())),
                    "tests_reliable": bool(m.sum() >= C.MIN_N_INFER),
                    "spec_target": spec,
                }
                rows_g.append(row)
                rows_c.append(dict(row))
    return pd.DataFrame(rows_m), pd.DataFrame(rows_g), pd.DataFrame(rows_c)


def split_group_tables(group_df: pd.DataFrame):
    """拆成两张**内容不同**的表（spec 2.7 同时列了它们，不能是一份内容的两个文件名）：

    - `a_group_recall.csv`：**单一主预算 K=20** 上的全部亚组召回（含 G0 阴性作特异度参照），
      即"这一刻各群体识别得怎么样"。
    - `a_group_curve.csv`：**跨全部 K** 的召回曲线，只保留主要群体 + 困难子群聚合，
      即"随题量怎么变"。
    """
    by = group_df[group_df["K"] == PRIMARY_K].copy()
    keep = ("G2", "G3", "G5", "G6", "G7", "hard_positive",
            "hard_near_boundary", "hard_positive_rest")
    curve = group_df[group_df["group"].isin(keep)].copy()
    return by.reset_index(drop=True), curve.reset_index(drop=True)


def miss_flip_hist(ctx, y_val, pc, thr, bin_width: int = 2, top: int = 46):
    """图3 的源表：漏报 vs 全部阳性在 flip_distance 上的分布（按等宽分箱计数）。

    直方图只由这张聚合表生成，不再画逐人点，便于追溯（`OUTPUT_CONVENTIONS` §6）。
    """
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    fd = np.clip(st["flip_distance"].to_numpy(float), 0, top - 1)
    pos = y_val == 1
    edges = np.arange(0, top + bin_width, bin_width)
    rows = []
    for policy in (C.STATIC_GREEDY, C.DYNAMIC_GREEDY, C.FIXED_HIGH_VALUE):
        pred = pred_at(pc, thr, policy, C.SPLIT_SEED, PRIMARY_K)
        miss = pos & (pred == 0)
        hm, _ = np.histogram(fd[miss], bins=edges)
        ha, _ = np.histogram(fd[pos], bins=edges)
        for j in range(len(edges) - 1):
            rows.append({
                "info_scope": SCOPE, "policy": policy, "K": PRIMARY_K,
                "spec_target": PRIMARY_SPEC,
                "bin_lo": float(edges[j]), "bin_hi": float(edges[j + 1]),
                "n_missed": int(hm[j]), "n_all_positive": int(ha[j]),
                "density_missed": float(hm[j] / max(1, hm.sum())),
                "density_all_positive": float(ha[j] / max(1, ha.sum())),
                "note": f"flip_distance 截断到 {top - 1}；同一批 val 阳性",
            })
    return pd.DataFrame(rows)


# ==========================================================================
# 漏报构成
# ==========================================================================
def miss_composition(ctx, y_val, pc, thr):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True).copy()
    st["hard_tier"] = np.where(st["hard_near_boundary"], "near_boundary",
                               np.where(st["hard_positive"], "hard_rest", "other"))
    pos_all = y_val == 1
    rows = []
    for policy, seed in method_list():
        for k in AB.BUDGETS:
            for spec in SPECS:
                pred = pred_at(pc, thr, policy, seed, k, spec)
                miss = pos_all & (pred == 0)
                n_miss = int(miss.sum())
                for dim in MISS_DIMS:
                    levels = pd.Series(_levels(st[dim]))
                    for lv in sorted(levels.unique()):
                        m_pos = pos_all & (levels == lv).to_numpy()
                        if not m_pos.any():
                            continue
                        m_fn = miss & (levels == lv).to_numpy()
                        rows.append({
                            "info_scope": SCOPE, "policy": policy, "seed": seed,
                            "method": method_label(policy, seed), "K": int(k),
                            "spec_target": spec, "dim": dim, "level": lv,
                            "positives": int(m_pos.sum()), "missed": int(m_fn.sum()),
                            "miss_rate_within_level": float(m_fn.sum() / m_pos.sum()),
                            "share_of_all_fn": float(m_fn.sum() / n_miss) if n_miss else np.nan,
                            "all_fn": n_miss,
                            "gate_recall": AB.gate(int(m_pos.sum())),
                        })
    return pd.DataFrame(rows)


def top_strata_misses(ctx, y_val, pc, thr, top_k: int = 12):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    pos_all = y_val == 1
    key_all = _levels(st["stratum_key"])
    rows = []
    for policy, seed in method_list():
        for k in AB.BUDGETS:
            pred = pred_at(pc, thr, policy, seed, k)
            miss = pos_all & (pred == 0)
            n_miss = int(miss.sum())
            for lv in pd.unique(key_all[pos_all]):
                m_pos = pos_all & (key_all == lv)
                m_fn = miss & (key_all == lv)
                rows.append({
                    "info_scope": SCOPE, "policy": policy, "seed": seed, "K": int(k),
                    "spec_target": PRIMARY_SPEC, "stratum_key": lv,
                    "positives": int(m_pos.sum()), "missed": int(m_fn.sum()),
                    "miss_rate_within_stratum": float(m_fn.sum() / m_pos.sum()),
                    "share_of_all_fn": float(m_fn.sum() / n_miss) if n_miss else np.nan,
                    "gate_recall": AB.gate(int(m_pos.sum())),
                })
    df = pd.DataFrame(rows)
    keep = [part.sort_values("missed", ascending=False).head(top_k)
            for _, part in df.groupby(["policy", "seed", "K"])]
    return pd.concat(keep, ignore_index=True).sort_values(
        ["policy", "seed", "K", "missed"], ascending=[True, True, True, False])


# ==========================================================================
# G3 内部细分群
# ==========================================================================
def g3_substrata(ctx, y_val, pc, thr, M):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    g3 = (st["group"] == "G3").to_numpy() & (y_val == 1)
    flip = pd.Series(_levels(st["flip_bin"]))
    sev = pd.Series(_levels(st["severity_quintile"]))
    dims = {
        "flip_bin": flip,
        "severity_quintile": sev,
        "trigger_factor": pd.Series(_levels(st["trigger_factor"])),
        "flip_x_severity": flip + "|sev" + sev,
        "pattern_size_tercile": pd.qcut(st["pattern_size"].rank(method="first"), 3,
                                        labels=["小", "中", "大"]).astype(str),
    }
    keys = [(p, s, k) for (p, s) in method_list() for k in SUBSTRATE_KS]
    preds = np.vstack([pred_at(pc, thr, p, s, k) for (p, s, k) in keys])
    rows = []
    for dim, series in dims.items():
        lv_arr = pd.Series(series).to_numpy(dtype=object)
        for lv in pd.unique(lv_arr[g3]):
            mask = g3 & (lv_arr == lv)
            if mask.sum() == 0:
                continue
            rate_b = AB.boot_rate(M, preds, mask)
            for i, (p, s, k) in enumerate(keys):
                lo, hi = AB.ci_percentile(rate_b[i])
                rows.append({
                    "info_scope": SCOPE, "policy": p, "seed": s,
                    "method": method_label(p, s), "K": int(k),
                    "spec_target": PRIMARY_SPEC, "dim": dim, "level": str(lv),
                    "group": "G3",
                    "N": int(mask.sum()), "positives": int(mask.sum()),
                    "recall": float(preds[i][mask].mean()),
                    "recall_ci_low": lo, "recall_ci_high": hi,
                    "missed": int((preds[i][mask] == 0).sum()),
                    "gate_recall": AB.gate(int(mask.sum())),
                })
    return pd.DataFrame(rows)


# ==========================================================================
# 控制变量
# ==========================================================================
def gap_decomposition(ctx, y_val, pc, thr, M, boot):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    group = st["group"].to_numpy(dtype=object)
    hard = st["hard_positive"].to_numpy(bool)
    near = st["hard_near_boundary"].to_numpy(bool)
    clusters = np.asarray(ctx.ds.pattern_hash[ctx.ids["val"]], dtype=object)
    contrasts = [
        ("G3_vs_G7", (group == "G3"), (group == "G7")),
        ("G3_vs_G6", (group == "G3"), (group == "G6")),
        ("G3_vs_G5", (group == "G3"), (group == "G5")),
        ("near_vs_rest_hard", hard & near, hard & ~near),
    ]
    strata_sets = {
        "flip_bin": _levels(st["flip_bin"]),
        "severity": _levels(st["severity_quintile"]),
        "both": np.asarray([f"{a}|{b}" for a, b in zip(_levels(st["flip_bin"]),
                                                       _levels(st["severity_quintile"]))],
                           dtype=object),
    }
    rows = []
    for policy, seed in method_list():
        for k in AB.BUDGETS:
            pred = pred_at(pc, thr, policy, seed, k)
            hits = pred.astype(float)
            for name, ma, mb in contrasts:
                if ma.sum() < 20 or mb.sum() < 20:
                    continue
                d = []
                for ix in boot:
                    a, b = ma[ix], mb[ix]
                    if a.any() and b.any():
                        d.append(pred[ix][a].mean() - pred[ix][b].mean())
                lo, hi = AB.ci_percentile(d)
                perm = AB.cluster_perm_p(clusters, hits, ma, mb)
                rec = {
                    "info_scope": SCOPE, "method": method_label(policy, seed),
                    "policy": policy, "seed": seed, "K": int(k),
                    "spec_target": PRIMARY_SPEC,
                    "method_a": name.split("_vs_")[0], "method_b": name.split("_vs_")[-1],
                    "contrast": name, "metric": "recall",
                    "adjust": "none", "point": float(pred[ma].mean() - pred[mb].mean()),
                    "lo": lo, "hi": hi,
                    "p_value_recommended": perm["p_perm"], "test": "cluster_permutation",
                    "n_perm": perm["reps"], "n_clusters": perm["n_clusters"],
                    "recall_a": float(pred[ma].mean()), "recall_b": float(pred[mb].mean()),
                    "n_a": int(ma.sum()), "n_b": int(mb.sum()),
                    "gate_recall_a": AB.gate(int(ma.sum())),
                    "gate_recall_b": AB.gate(int(mb.sum())),
                    "strata_source": "full90_posthoc",
                }
                rows.append(rec)
                for adj, labs in strata_sets.items():
                    mh = AB.mh_perm_p(clusters, hits, ma, mb, labs)
                    # MH 池化差的 CI：用同一批 bootstrap 重抽样逐轮重算
                    lv = pd.unique(labs[ma | mb])
                    cid = np.full(labs.size, -1)
                    for j, x in enumerate(lv):
                        cid[labs == x] = j
                    rec2, n_a_c = _boot_cells(M, pred, ma, cid, len(lv))
                    rec3, n_b_c = _boot_cells(M, pred, mb, cid, len(lv))
                    w = n_a_c * n_b_c / np.maximum(n_a_c + n_b_c, 1e-9)
                    ok = np.isfinite(rec2) & np.isfinite(rec3) & (w > 0)
                    num = np.where(ok, w * (rec2 - rec3), 0.0).sum(axis=0)
                    den = np.where(ok, w, 0.0).sum(axis=0)
                    pooled = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
                    plo, phi = AB.ci_percentile(pooled)
                    rows.append({
                        **{kk: rec[kk] for kk in ("info_scope", "method", "policy", "seed",
                                                  "K", "spec_target", "method_a", "method_b",
                                                  "contrast", "metric", "recall_a", "recall_b",
                                                  "n_a", "n_b", "gate_recall_a",
                                                  "gate_recall_b", "strata_source")},
                        "adjust": adj, "point": mh["point"], "lo": plo, "hi": phi,
                        "p_value_recommended": mh["p_perm"], "test": "mh_cluster_permutation",
                        "n_perm": mh["reps"], "n_clusters": perm["n_clusters"],
                        "n_strata": mh.get("n_strata"),
                    })
    return AB.add_fdr(pd.DataFrame(rows), p_col="p_value_recommended", q_col="q_bh")


def _boot_cells(M, pred, base_mask, cid, n_cells):
    S, B = n_cells, M.shape[0]
    rec = np.full((S, B), np.nan)
    cnt = np.zeros((S, B))
    Pm = np.where(base_mask, np.asarray(pred, dtype=np.float32), 0.0)
    for c in range(n_cells):
        m = ((cid == c) & base_mask).astype(np.float32)
        if m.sum() == 0:
            continue
        den = M @ m
        num = M @ (Pm * m)
        ok = den > 0
        cnt[c, ok] = den[ok]
        rec[c, ok] = num[ok] / den[ok]
    return rec, cnt


def _fit_logit(X, y, C_reg=1.0):
    return LogisticRegression(C=C_reg, max_iter=2000, solver="lbfgs").fit(X, y)


def control_models(ctx, y_val, pc, thr, boot, n_boot: int = 300):
    """阳性子样本上 P(漏报) 的嵌套模型：控制 flip_distance / 严重度后模式是否仍有解释力。

    M1 仅分组（G3/G5/G6 vs G7）；M2 仅控制量；M3 = M2 + 分组；M4 = M2 + 达阈值因子数。
    控制量与分组都来自**完整 90 题**（事后派生），故整表 `info_scope=full90`，
    单独出 `*_full90.csv`，不与 partial_K 的性能表并列。
    """
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    boot_sets = {(PRIMARY_POLICY, k) for k in AB.BUDGETS} | {
        (C.DYNAMIC_GREEDY, PRIMARY_K), (C.FIXED_HIGH_VALUE, PRIMARY_K)}
    flip = _levels(st["flip_bin"])
    overlap = st["hard_positive"].to_numpy(bool) & np.isin(flip, ["6-10", "11-20"])
    rows = []
    for policy, seed in method_list():
        for k in AB.BUDGETS:
            pred = pred_at(pc, thr, policy, seed, k)
            blocks = [("all_positive", y_val == 1),
                      ("hard_positive", st["hard_positive"].to_numpy(bool))]
            if policy == PRIMARY_POLICY:
                # 共同支撑内（flip_bin 6-10/11-20）的子样本：分组比较最具可解释性
                blocks.append(("hard_overlap_flip_6_20", overlap))
            for block, mask in blocks:
                if mask.sum() < 100:
                    continue
                sub = st[mask].reset_index(drop=True)
                yy = (1 - pred[mask]).astype(int)
                if yy.min() == yy.max():
                    continue
                grp = sub["group"].astype(str).to_numpy()
                ctrl = np.column_stack([sub["flip_distance_z"].to_numpy(float),
                                        sub["total"].to_numpy(float),
                                        sub["max_factor_mean"].to_numpy(float)])
                models = {
                    "M1_group_only": np.column_stack(
                        [(grp == g).astype(float) for g in ("G3", "G5", "G6")]),
                    "M2_controls_only": ctrl,
                    "M3_controls_plus_group": np.column_stack(
                        [ctrl, np.column_stack([(grp == g).astype(float)
                                                for g in ("G3", "G5", "G6")])]),
                    "M4_controls_plus_ncond": np.column_stack(
                        [ctrl, sub["n_conditions"].to_numpy(float)]),
                }
                fits = {n: _fit_logit(X, yy) for n, X in models.items()}
                aucs = {n: float(roc_auc_score(yy, fits[n].predict_proba(models[n])[:, 1]))
                        for n in models}
                rec = {
                    "info_scope": SCOPE_FULL, "usable_for_deployment": False,
                    "method": method_label(policy, seed), "policy": policy, "seed": seed,
                    "K": int(k), "spec_target": PRIMARY_SPEC, "block": block,
                    "N": int(mask.sum()), "positives": int(mask.sum()),
                    "miss_rate": float(yy.mean()),
                    "auc_M1_group_only": aucs["M1_group_only"],
                    "auc_M2_controls_only": aucs["M2_controls_only"],
                    "auc_M3_controls_plus_group": aucs["M3_controls_plus_group"],
                    "auc_M4_controls_plus_ncond": aucs["M4_controls_plus_ncond"],
                    "dAUC_M3_minus_M2": aucs["M3_controls_plus_group"] - aucs["M2_controls_only"],
                    "dAUC_M4_minus_M2": aucs["M4_controls_plus_ncond"] - aucs["M2_controls_only"],
                    "dAUC_M1_minus_M2": aucs["M1_group_only"] - aucs["M2_controls_only"],
                    "boot_reps": 0,
                }
                if (policy, k) in boot_sets:
                    deltas = {kk: [] for kk in ("M3_minus_M2", "M4_minus_M2", "M1_minus_M2")}
                    coef = []
                    pos_rows = np.where(mask)[0]
                    for ix in boot[:n_boot]:
                        ixpos = np.searchsorted(pos_rows, ix[mask[ix]])
                        yb = yy[ixpos]
                        if yb.size < 50 or yb.min() == yb.max() or yb.sum() < 5:
                            continue
                        try:
                            a = {}
                            fit_m3 = None
                            for n in models:
                                Xi = models[n][ixpos]
                                f = _fit_logit(Xi, yb)
                                a[n] = roc_auc_score(yb, f.predict_proba(Xi)[:, 1])
                                if n == "M3_controls_plus_group":
                                    fit_m3 = f
                        except Exception:
                            continue
                        deltas["M3_minus_M2"].append(
                            a["M3_controls_plus_group"] - a["M2_controls_only"])
                        deltas["M4_minus_M2"].append(
                            a["M4_controls_plus_ncond"] - a["M2_controls_only"])
                        deltas["M1_minus_M2"].append(a["M1_group_only"] - a["M2_controls_only"])
                        coef.append(fit_m3.coef_[0])
                    for key, v in deltas.items():
                        lo, hi = AB.ci_percentile(v)
                        rec[f"dAUC_{key}_ci_low"] = lo
                        rec[f"dAUC_{key}_ci_high"] = hi
                        rec[f"dAUC_{key}_p_boot_descriptive"] = AB.p_from_boot(v)
                        rec[f"dAUC_{key}_boot_gt0"] = (float(np.mean(np.asarray(v) > 0))
                                                      if v else np.nan)
                    co = np.asarray(coef, dtype=float)
                    for j, name in enumerate(("flip_distance_z", "total", "max_factor_mean",
                                              "is_G3", "is_G5", "is_G6")):
                        rec[f"coef_{name}"] = float(fits["M3_controls_plus_group"].coef_[0][j])
                        if co.ndim == 2 and co.shape[0] >= 20:
                            lo, hi = AB.ci_percentile(co[:, j])
                        else:                     # 没做 bootstrap 的行不得给出零宽 CI
                            lo, hi = np.nan, np.nan
                        rec[f"coef_{name}_ci_low"] = lo
                        rec[f"coef_{name}_ci_high"] = hi
                    rec["boot_reps"] = len(deltas["M3_minus_M2"])
                else:
                    # 说明：未做 bootstrap 的行只报点估计；CI 一律 NaN，避免把
                    # "点估计当区间"混进报告（见 deviations.md D-A5）。
                    for name in ("flip_distance_z", "total", "max_factor_mean",
                                 "is_G3", "is_G5", "is_G6"):
                        rec[f"coef_{name}"] = float(
                            fits["M3_controls_plus_group"].coef_[0][
                                ("flip_distance_z", "total", "max_factor_mean",
                                 "is_G3", "is_G5", "is_G6").index(name)])
                        rec[f"coef_{name}_ci_low"] = np.nan
                        rec[f"coef_{name}_ci_high"] = np.nan
                rows.append(rec)
    return AB.add_fdr(pd.DataFrame(rows), p_col="dAUC_M3_minus_M2_p_boot_descriptive",
                      q_col="q_bh")


def exact_match_table(ctx, y_val, pc, thr):
    """G3 vs G7 的分层精确匹配召回（三种分层方案），并给出共同支撑覆盖。

    **关键发现（这一节本身是结果）**：G3 与 G7 在 `flip_distance` 上几乎不重叠
    （G3 中位 3 分、G7 中位 39 分），按 flip_bin × 严重度做双重匹配时**没有任何共同格**。
    因此"控制后 G3 是否仍更难"不能只靠分组回归——必须同时报告共同支撑有多少。
    """
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    group = st["group"].to_numpy(dtype=object)
    schemes = {
        "flip_bin": _levels(st["flip_bin"]),
        "severity": _levels(st["severity_quintile"]),
        "flip_x_severity": np.asarray([f"{a}|sev{b}" for a, b in
                                       zip(_levels(st["flip_bin"]),
                                           _levels(st["severity_quintile"]))], dtype=object),
    }
    rows = []
    for scheme, cells in schemes.items():
        for k in AB.BUDGETS:
            pred = pred_at(pc, thr, PRIMARY_POLICY, C.SPLIT_SEED, k)
            for lv in pd.unique(cells):
                ma = (cells == lv) & (group == "G3")
                mb = (cells == lv) & (group == "G7")
                if ma.sum() == 0 or mb.sum() == 0:
                    continue
                rows.append({
                    "info_scope": SCOPE, "scheme": scheme,
                    "method": f"{PRIMARY_POLICY}__{lv}", "K": int(k),
                    "spec_target": PRIMARY_SPEC, "cell": str(lv), "group": "G3_vs_G7",
                    "N": int(ma.sum() + mb.sum()), "positives": int(ma.sum() + mb.sum()),
                    "n_G3": int(ma.sum()), "recall_G3": float(pred[ma].mean()),
                    "n_G7": int(mb.sum()), "recall_G7": float(pred[mb].mean()),
                    "diff": float(pred[ma].mean() - pred[mb].mean()),
                    "gate_recall": AB.gate(int(min(ma.sum(), mb.sum()))),
                    "strata_source": "full90_posthoc",
                })
            if not any(r["scheme"] == scheme and r["K"] == k for r in rows):
                rows.append({
                    "info_scope": SCOPE, "scheme": scheme,
                    "method": f"{PRIMARY_POLICY}__no_shared_cell", "K": int(k),
                    "spec_target": PRIMARY_SPEC, "cell": "", "group": "G3_vs_G7",
                    "N": 0, "positives": 0, "n_G3": 0, "recall_G3": np.nan,
                    "n_G7": 0, "recall_G7": np.nan, "diff": np.nan,
                    "gate_recall": "count_only", "strata_source": "full90_posthoc",
                })
    return pd.DataFrame(rows)


def common_support(ctx):
    """G3 与 G7 在各分层方案下的共同支撑覆盖（提醒读者分组比较的外推范围）。"""
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    group = st["group"].to_numpy(dtype=object)
    schemes = {
        "flip_bin": _levels(st["flip_bin"]),
        "severity": _levels(st["severity_quintile"]),
        "flip_x_severity": np.asarray([f"{a}|sev{b}" for a, b in
                                       zip(_levels(st["flip_bin"]),
                                           _levels(st["severity_quintile"]))], dtype=object),
        "flip_bin_(6-10/11-20)": np.where(
            np.isin(_levels(st["flip_bin"]), ["6-10", "11-20"]), "overlap", "outside"),
    }
    rows = []
    for scheme, cells in schemes.items():
        shared = [lv for lv in pd.unique(cells)
                  if ((cells == lv) & (group == "G3")).any()
                  and ((cells == lv) & (group == "G7")).any()]
        m3 = np.isin(cells, shared) & (group == "G3")
        m7 = np.isin(cells, shared) & (group == "G7")
        rows.append({
            "info_scope": SCOPE, "scheme": scheme,
            "n_cells_shared": int(len(shared)),
            "n_G3_total": int((group == "G3").sum()),
            "n_G3_in_shared": int(m3.sum()),
            "share_G3_in_shared": float(m3.sum() / max(1, (group == "G3").sum())),
            "n_G7_total": int((group == "G7").sum()),
            "n_G7_in_shared": int(m7.sum()),
            "share_G7_in_shared": float(m7.sum() / max(1, (group == "G7").sum())),
            "shared_levels": ";".join(map(str, shared[:8])),
            "strata_source": "full90_posthoc",
        })
    return pd.DataFrame(rows)


# ==========================================================================
# 配对检验（同人、同特异度）
# ==========================================================================
def paired_tests(ctx, y_val, pc, thr, boot):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    group = st["group"].to_numpy(dtype=object)
    pos = y_val == 1
    masks = {"all_positive": pos,
             "hard_positive": st["hard_positive"].to_numpy(bool),
             "G3": (group == "G3") & pos, "G7": (group == "G7") & pos}
    pairs = [
        (C.DYNAMIC_GREEDY, C.STATIC_GREEDY), (C.DYNAMIC_GREEDY, C.FIXED_HIGH_VALUE),
        (C.STATIC_GREEDY, C.FIXED_HIGH_VALUE), (C.STATIC_GREEDY, C.ORIGINAL_ORDER),
        (C.FIXED_HIGH_VALUE, C.ORIGINAL_ORDER), (C.RULE_AWARE_REF, C.STATIC_GREEDY),
        (C.RANDOM, C.ORIGINAL_ORDER),
    ]
    clusters = np.asarray(ctx.ds.pattern_hash[ctx.ids["val"]], dtype=object)
    rows = []
    for pa, pb in pairs:
        for k in AB.BUDGETS:
            preda = pred_at(pc, thr, pa, C.SPLIT_SEED, k)
            predb = pred_at(pc, thr, pb, C.SPLIT_SEED, k)
            spec_a = 1 - preda[~pos].mean()
            spec_b = 1 - predb[~pos].mean()
            for name, m in masks.items():
                d = []
                for ix in boot:
                    mm = m[ix]
                    if mm.any():
                        d.append(preda[ix][mm].mean() - predb[ix][mm].mean())
                lo, hi = AB.ci_percentile(d)
                mc = V.mcnemar_exact(y_val[m], preda[m], predb[m])
                rows.append({
                    "info_scope": SCOPE, "method_a": method_label(pa, C.SPLIT_SEED),
                    "method_b": method_label(pb, C.SPLIT_SEED), "metric": "recall",
                    "K": int(k), "subset": name, "spec_target": PRIMARY_SPEC,
                    "N": int(m.sum()), "positives": int(m.sum()),
                    "recall_a": float(preda[m].mean()), "recall_b": float(predb[m].mean()),
                    "point": float(preda[m].mean() - predb[m].mean()),
                    "lo": lo, "hi": hi,
                    "p_value_recommended": mc["p_value"], "test": "mcnemar_exact",
                    "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
                    "n_discordant": mc["n_discordant"],
                    "p_boot_descriptive": AB.p_from_boot(d),
                    "n_boot": len(boot), "n_clusters": int(pd.unique(clusters[m]).size),
                    "spec_a": float(spec_a), "spec_b": float(spec_b),
                    "spec_gap": float(spec_a - spec_b),
                    "spec_matched": bool(abs(spec_a - spec_b) <= AB.SPEC_MATCH_TOL),
                    "gate_recall": AB.gate(int(m.sum())),
                    "delta_equivalence": V.delta_equivalence(
                        float(preda[m].mean() - predb[m].mean()), lo, hi),
                })
    return AB.add_fdr(pd.DataFrame(rows), p_col="p_value_recommended", q_col="q_bh")


def trend_by_budget(ctx, y_val, pc, thr):
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    group = st["group"].to_numpy(dtype=object)
    pos = y_val == 1
    masks = {"all_positive": pos, "G3": (group == "G3") & pos, "G7": (group == "G7") & pos,
             "hard_positive": st["hard_positive"].to_numpy(bool),
             "hard_near_boundary": st["hard_near_boundary"].to_numpy(bool),
             "hard_positive_rest": (st["hard_positive"].to_numpy(bool)
                                   & ~st["hard_near_boundary"].to_numpy(bool))}
    rows = []
    for policy, seed in method_list():
        curves = {}
        for k in AB.BUDGETS:
            pred = pred_at(pc, thr, policy, seed, k)
            for name, m in masks.items():
                curves.setdefault(name, []).append(float(pred[m].mean()) if m.any() else np.nan)
        for name, vals in curves.items():
            v = np.asarray(vals, dtype=float)
            slope = (float(np.polyfit(np.asarray(AB.BUDGETS, float), v, 1)[0])
                     if np.isfinite(v).all() else np.nan)
            rows.append({
                "info_scope": SCOPE, "policy": policy, "seed": seed,
                "method": method_label(policy, seed), "subset": name,
                **{f"recall_K{k}": float(x) for k, x in zip(AB.BUDGETS, v)},
                "delta_K40_minus_K5": float(v[-1] - v[0]), "slope_per_item": slope,
                "positives": int(masks[name].sum()),
                "gate_recall": AB.gate(int(masks[name].sum())),
            })
    return pd.DataFrame(rows)


# ==========================================================================
# 图
# ==========================================================================
def figures(curve: pd.DataFrame, miss: pd.DataFrame, y_val, pc, thr, st, hist: pd.DataFrame):
    import matplotlib.pyplot as plt
    viz.setup_style()
    made = []
    # 图 1：各阳性群体召回曲线
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True, sharey=True)
    for ax, policy in zip(axes.ravel(), AB.POLICIES_A):
        part = curve[(curve["policy"] == policy) & (curve["seed"] == C.SPLIT_SEED)]
        for g in ("G2", "G3", "G5", "G6", "G7", "hard_positive", "hard_near_boundary"):
            sub = part[part["group"] == g].sort_values("K")
            if sub.empty:
                continue
            style = "--" if g in ("G2", "hard_near_boundary") else "-"
            lw = 2.0 if g == "hard_positive" else 1.1
            ax.plot(sub["K"], sub["recall"], style, lw=lw, marker="o", ms=2.6,
                    color=viz.GROUP_COLORS.get(g, "#444"), label=g)
        ax.set_title(policy, fontsize=8)
        ax.set_xlabel("K（固定题量）")
        ax.set_ylabel("同特异度 0.90 下召回")
        ax.set_ylim(0, 1.02)
    axes[0, 0].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle("图1 各阳性群体召回随固定题量 K 的变化（val；阈值取自 calib；特异度 0.90；"
                 "info_scope=answered_k）", fontsize=9)
    made.append(viz.save(fig, "a_fig1_recall_by_budget.png", sub="a"))

    # 图 2：漏报的群体 / 翻转距离构成
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
    sub = miss[(miss["dim"] == "group") & (miss["spec_target"] == PRIMARY_SPEC)
               & (miss["K"].isin([10, 20, 40])) & (miss["seed"] == C.SPLIT_SEED)]
    piv = sub.pivot_table(index=["policy", "K"], columns="level", values="share_of_all_fn")
    piv = piv.reindex(columns=[g for g in GROUP_ORDER if g in piv.columns]).fillna(0.0)
    piv.plot(kind="bar", stacked=True, ax=axes[0],
             color=[viz.GROUP_COLORS.get(str(c), "#777") for c in piv.columns])
    axes[0].set_ylabel("占全部漏报的比例")
    axes[0].set_xlabel("策略 × K")
    axes[0].set_title("漏报的群体构成", fontsize=8)
    axes[0].legend(fontsize=6, frameon=False)
    axes[0].tick_params(axis="x", labelsize=6)
    sub2 = miss[(miss["dim"] == "flip_bin") & (miss["spec_target"] == PRIMARY_SPEC)
                & (miss["K"] == PRIMARY_K) & (miss["seed"] == C.SPLIT_SEED)]
    order = [x for x in ("<=1", "2-5", "6-10", "11-20", "21-40", ">40")
             if x in set(sub2["level"])]
    piv2 = sub2.pivot_table(index="policy", columns="level", values="share_of_all_fn")
    piv2 = piv2.reindex(columns=order)
    piv2.plot(kind="bar", stacked=True, ax=axes[1], colormap="viridis")
    axes[1].set_ylabel("占全部漏报的比例")
    axes[1].set_xlabel(f"策略（K={PRIMARY_K}）")
    axes[1].set_title("漏报的翻转距离构成", fontsize=8)
    axes[1].legend(fontsize=6, frameon=False, title="flip_distance（分）", title_fontsize=6)
    axes[1].tick_params(axis="x", labelsize=6)
    fig.suptitle("图2 各算法漏报样本的群体构成（val，同特异度 0.90，"
                 "info_scope=answered_k；源表 a_miss_composition.csv）", fontsize=9)
    made.append(viz.save(fig, "a_fig2_miss_composition.png", sub="a"))

    # 图 3：漏报样本的翻转距离分布（严格由 a_miss_flip_hist.csv 生成）
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    for policy in (C.STATIC_GREEDY, C.DYNAMIC_GREEDY, C.FIXED_HIGH_VALUE):
        part = hist[hist["policy"] == policy].sort_values("bin_lo")
        centers = (part["bin_lo"] + part["bin_hi"]) / 2
        axes[0].step(centers, part["density_missed"], where="mid", lw=1.3,
                     label=f"漏报 · {policy}")
    part = hist[hist["policy"] == C.STATIC_GREEDY].sort_values("bin_lo")
    axes[0].step((part["bin_lo"] + part["bin_hi"]) / 2, part["density_all_positive"],
                 where="mid", lw=1.8, color="#111", label="全部阳性（同表）")
    axes[0].set_xlabel("flip_distance（分，截断到 45）")
    axes[0].set_ylabel("占比")
    axes[0].legend(fontsize=6, frameon=False)
    axes[0].set_title(f"漏报 vs 全部阳性的翻转距离分布（K={PRIMARY_K}）", fontsize=8)
    part = hist[hist["policy"] == C.STATIC_GREEDY].sort_values("bin_lo")
    axes[1].bar(part["bin_lo"] + 1, part["n_missed"], width=1.7, color="#c0392b",
                label="漏报")
    axes[1].bar(part["bin_lo"] + 1, part["n_all_positive"], width=1.7, alpha=0.28,
                color="#2980b9", label="全部阳性")
    axes[1].set_xlabel("flip_distance（分）")
    axes[1].set_ylabel("人数")
    axes[1].legend(fontsize=6, frameon=False)
    axes[1].set_title(f"计数（{C.STATIC_GREEDY}，K={PRIMARY_K}）", fontsize=8)
    fig.suptitle("图3 漏报样本的翻转距离分布（val，同特异度 0.90，"
                 "info_scope=answered_k）", fontsize=9)
    made.append(viz.save(fig, "a_fig3_flip_distance_missed.png", sub="a"))
    return made


# ==========================================================================
# 出表自检（OUTPUT_CONVENTIONS §4）
# ==========================================================================
def check_table(df: pd.DataFrame, kind: str, path: str) -> None:
    need = {"metric": ["info_scope", "recall"],
            "subgroup": ["group", "N", "positives", "recall"],
            "paired": ["point", "lo", "hi", "p_value_recommended", "info_scope"],
            "workpoint": ["threshold_from_calib", "degenerate", "info_scope"],
            "other": ["info_scope"],
            "full90": ["info_scope", "usable_for_deployment"]}[kind]
    miss = [c for c in need if c not in df.columns]
    assert not miss, f"{path}: 缺列 {miss}"
    assert "p_two_sided" not in df.columns, f"{path}: 用了已删除的 p_two_sided"
    assert not ({"record_id", "pattern_hash"} & set(df.columns)), f"{path}: 含逐人字段"
    assert "gate" not in df.columns, f"{path}: 请改 gate_recall / gate_records"
    if kind != "full90" and "info_scope" in df.columns and (df["info_scope"] == "full90").any():
        raise AssertionError(f"{path}: full90 行必须单独出表")
    V.require_scope_column(df)
    print(f"[lint ok] {path}: {len(df)} 行")


def main() -> int:
    t0 = time.time()
    ctx = AB.build_ctx(with_hgb=False)
    runs = load_runs()
    y_cal, y_val, pc, thr = build_scores(ctx, runs)
    st = ctx.strata.iloc[ctx.ids["val"]].reset_index(drop=True)
    clusters = np.asarray(ctx.ds.pattern_hash[ctx.ids["val"]], dtype=object)
    assert clusters.size == y_val.size, "pattern_hash 与 val 记录未一一对齐"
    boot = AB.boot_indices(clusters, reps=AB.REPS, seed=AB.BOOT_SEED)
    M = AB.boot_multiplicity(boot, y_val.size)
    print(f"[boot] {len(boot)} 轮聚类重抽样 / {len(pd.unique(clusters))} 个簇")

    overall, group_all, curve_all = metric_and_group_tables(ctx, y_val, pc, thr, M)
    group_df, curve = split_group_tables(group_all)
    print(f"[1/8] 总体+分组 {time.time() - t0:.1f}s")
    miss = miss_composition(ctx, y_val, pc, thr)
    topmiss = top_strata_misses(ctx, y_val, pc, thr)
    print(f"[2/8] 漏报构成 {time.time() - t0:.1f}s")
    g3sub = g3_substrata(ctx, y_val, pc, thr, M)
    print(f"[3/8] G3 细分群 {time.time() - t0:.1f}s")
    gaps = gap_decomposition(ctx, y_val, pc, thr, M, boot)
    print(f"[4/8] gap 分解 + MH 置换 {time.time() - t0:.1f}s")
    models = control_models(ctx, y_val, pc, thr, boot)
    print(f"[5/8] 控制模型 {time.time() - t0:.1f}s")
    exact = exact_match_table(ctx, y_val, pc, thr)
    support = common_support(ctx)
    pairs = paired_tests(ctx, y_val, pc, thr, boot)
    print(f"[6/8] 精确匹配 + 配对 {time.time() - t0:.1f}s")
    trend = trend_by_budget(ctx, y_val, pc, thr)
    part = AB.partition_report(ctx)
    hist = miss_flip_hist(ctx, y_val, pc, thr)
    print(f"[7/8] 趋势 + 分区 + 图3源表 {time.time() - t0:.1f}s")

    files = [
        ("a_overall_by_budget.csv", overall, "metric"),
        ("a_group_recall.csv", group_df, "subgroup"),
        ("a_group_curve.csv", curve, "subgroup"),
        ("a_miss_composition.csv", miss, "other"),
        ("a_miss_by_stratum.csv", topmiss, "other"),
        ("a_g3_substrata.csv", g3sub, "subgroup"),
        ("a_severity_controlled.csv", gaps, "paired"),
        ("a_exact_match_strata.csv", exact, "other"),
        ("a_common_support.csv", support, "other"),
        ("a_control_models_full90.csv", models, "full90"),
        ("a_paired_tests.csv", pairs, "paired"),
        ("a_trend_by_budget.csv", trend, "other"),
        ("a_partition_power.csv", part, "other"),
        ("a_miss_flip_hist.csv", hist, "other"),
    ]
    for name, df, kind in files:
        check_table(df, kind, f"outputs/a/{name}")
        AB.write_csv(df, OUT / name)
    figs = figures(curve, miss, y_val, pc, thr, st, hist)
    print(f"[8/8] 图 {time.time() - t0:.1f}s")

    AB.write_json({
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "budgets": list(AB.BUDGETS), "specs": list(SPECS),
        "primary": {"policy": PRIMARY_POLICY, "K": PRIMARY_K, "spec": PRIMARY_SPEC},
        "bootstrap": {"reps": AB.REPS, "seed": AB.BOOT_SEED,
                      "n_clusters": int(len(pd.unique(clusters))),
                      "cluster_unit": "pattern_hash"},
        "inference": {"paired": "McNemar 精确", "independent_groups": "簇水平随机化 500 次",
                      "thresholds": "calib 分区；val 只报告"},
        "info_scope": {SCOPE: "partial_K（可部署）", SCOPE_FULL: "完整 90 题（仅解释用）"},
        "figures": [str(p.name) for p in figs],
        "rows": {n: int(len(d)) for n, d, _ in files},
        "seconds": round(time.time() - t0, 1),
    }, OUT / "a_analysis_manifest.json")
    print(f"完成：{time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
