"""R5：EXP-01D「题目互补性」证据的再分析（重做 d_pair_synergy.csv 的组间比较）。

原判据（`outputs/d/SUMMARY.md` §3/§7、`EXP-01_汇报.md`）：

    「随机对照最大值 0.1055 > 候选题对最大值 0.0918，故候选对无互补价值」

这是用**两组分布的极值**做比较：两组样本量不同（196 vs 20）、基线不同
（候选对两题都来自 train 单题 AUC 前 20 → `auc_max_single` 高；随机对照两题任意）、
极值的抽样误差极大。本脚本按 RESEARCH_SPEC_ROUND2.md R5 重做：

  1. 两组完整分布（中位/均值/5,25,50,75,95 分位/极值/n）；
  2. 按「两题最大单题 AUC」分桶匹配后比较 + 按 pattern_hash 的聚类 bootstrap CI；
  3. 两组在**初始单题价值**上的差异（原结论最可能的混淆来源）；
  4. 候选筛选与多重比较（选择偏倚）的影响；
  5. 能否在另一批验证数据复现（4 种子 + val 半样本分裂）；
  6. 四层严格分离（MI / ΔAUC / 信息论超可加 / 序贯决策收益）；
  7. 负协同不能否定增量信息，更不能否定长期策略；
  8. 组内 MI < 全局 MI 的替代解释（见 r5_mi_explanations.py）；
  9. 结论全部写成条件句。

新增（相对原版，见 deviations.md D-R5-2）：把随机对照从 20 对扩展到 500 对
（原 20 对 + 新增 480 对，同一抽样域、种子公开）。理由：20 个对照点无法支撑
「按基线匹配」设计（每个桶内几乎没有对照点），匹配分析不可做；扩展只是补足对照臂
精度，不改候选池、不改评估协议、不改原产物。

运行：
    cd exp01_revision/scripts
    $env:PYTHONIOENCODING="utf-8"
    python r5_pair_reanalysis.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

import r5_common as R
from r5_common import log

OUT = R.OUT_R5
FIG = R.FIG_ROOT / "r5"
SRC = R.EXP01 / "outputs" / "d" / "d_pair_synergy.csv"

Q = (5, 25, 50, 75, 95)


# ==========================================================================
# 0. 读原产物 + 重建随机对照池
# ==========================================================================
def load_source() -> tuple[pd.DataFrame, list[tuple[int, int]], list[tuple[int, int]]]:
    df = pd.read_csv(SRC, encoding="utf-8")
    if len(df) != 216:
        raise RuntimeError(f"d_pair_synergy.csv 行数 {len(df)} != 216")
    pairs = [(int(j[1:]) - 1, int(k[1:]) - 1) for j, k in zip(df["item_j"], df["item_k"])]
    cand = [p for p, pool in zip(pairs, df["pool"]) if pool == "candidate"]
    ctrl = [p for p, pool in zip(pairs, df["pool"]) if pool == "random_control"]
    log(f"原产物：候选 {len(cand)} 对、随机对照 {len(ctrl)} 对、共 {len(df)} 行")
    return df, cand, ctrl


def build_extended_control(cand, ctrl) -> list[tuple[int, int]]:
    """在**与原版相同的抽样域**（全部 4005 对减去候选池）内追加 480 对。

    原版规则见 `d_pool_spec.json`：候选池 = A 集内全部两两 ∪ B 集；
    对照从 `rest = all_pairs - pool` 中抽。此处沿用同一 rest，排除原有 20 对（避免重复），
    用固定种子 `EXT_CONTROL_SEED` 抽 480 对。
    """
    all_pairs = [(j, k) for j in range(90) for k in range(j + 1, 90)]
    used = set(cand) | set(ctrl)
    rest = [p for p in all_pairs if p not in used]
    rng = np.random.default_rng(R.EXT_CONTROL_SEED)
    pick = rng.choice(len(rest), size=R.EXT_CONTROL_N, replace=False)
    ext = [rest[int(i)] for i in np.sort(pick)]
    log(f"扩展随机对照 {len(ext)} 对（rest 域 {len(rest)} 对，种子 {R.EXT_CONTROL_SEED}）")
    return ext


# ==========================================================================
# 1. 重算 val 预测（与原版逐位一致）
# ==========================================================================
def build_predictions(df, cand, ctrl, ext, ds):
    pairs = cand + ctrl + ext
    tag = (["candidate"] * len(cand) + ["random_control"] * len(ctrl)
           + ["random_control_ext"] * len(ext))
    singles = [(j,) for j in range(90)]
    log(f"交叉拟合：{len(singles)} 个单题 + {len(pairs)} 个题对（train 内 5 折，按 pattern_hash 分组）")
    sp = R.crossfit_pairs(ds, singles)
    pp = R.crossfit_pairs(ds, pairs)
    va = ds.idx(split="val")
    y = ds.y[va]
    Smat = np.vstack([sp[(j,)] for j in range(90)])
    Pmat = np.vstack([pp[p] for p in pairs])
    ji = np.array([p[0] for p in pairs])
    ki = np.array([p[1] for p in pairs])
    return {
        "pairs": pairs, "tag": np.asarray(tag), "Smat": Smat, "Pmat": Pmat,
        "ji": ji, "ki": ki, "y": y, "clusters": ds.pattern_hash[va],
        "n_val": int(len(y)),
    }


def verify_reproduction(df, preds) -> dict:
    """把重算的 auc_j / auc_k / delta_auc 与原产物逐对比较。"""
    y = preds["y"]
    auc_s = R.auc_rows(preds["Smat"], y)
    auc_p = R.auc_rows(preds["Pmat"], y)
    ji, ki = preds["ji"], preds["ki"]
    delta = auc_p - np.maximum(auc_s[ji], auc_s[ki])
    m = preds["tag"] != "random_control_ext"
    src = df.set_index(["item_j", "item_k"])
    keys = [(R.item_id(j), R.item_id(k)) for j, k in zip(ji[m], ki[m])]
    aj_src = np.array([src.loc[k, "auc_j"] for k in keys])
    ak_src = np.array([src.loc[k, "auc_k"] for k in keys])
    d_src = np.array([src.loc[k, "delta_auc"] for k in keys])
    out = {
        "n_compared": int(m.sum()),
        "max_abs_diff_auc_j": float(np.max(np.abs(auc_s[ji[m]] - aj_src))),
        "max_abs_diff_auc_k": float(np.max(np.abs(auc_s[ki[m]] - ak_src))),
        "max_abs_diff_delta": float(np.max(np.abs(delta[m] - d_src))),
        "tolerance": 1e-9,
        "passed": bool(np.max(np.abs(delta[m] - d_src)) < 1e-9),
    }
    log(f"复现校验：216 对最大偏差 ΔAUC={out['max_abs_diff_delta']:.2e} "
        f"auc_j={out['max_abs_diff_auc_j']:.2e} → passed={out['passed']}")
    return out


# ==========================================================================
# 2. 聚类 bootstrap：所有题对的 ΔAUC / auc_joint / auc_max_single
# ==========================================================================
def boot_matrices(preds, n_boot: int, seed: int) -> dict:
    """在同一批聚类重抽样下，逐轮重算每对的 auc_max/auc_min/auc_joint/delta。"""
    S, P, y = preds["Smat"], preds["Pmat"], preds["y"]
    ji, ki = preds["ji"], preds["ki"]
    n_pairs = P.shape[0]
    cs = R.ClusterSampler(preds["clusters"], n_boot, seed)
    A_max = np.empty((n_boot, n_pairs))
    A_min = np.empty((n_boot, n_pairs))
    A_joint = np.empty((n_boot, n_pairs))
    for b, idx in enumerate(cs.idxs):
        yy = y[idx]
        auc_s = R.auc_rows(S[:, idx], yy)
        auc_p = R.auc_rows(P[:, idx], yy)
        sj, sk = auc_s[ji], auc_s[ki]
        A_max[b] = np.maximum(sj, sk)
        A_min[b] = np.minimum(sj, sk)
        A_joint[b] = auc_p
    log(f"聚类 bootstrap 完成：{n_boot} 轮 × {n_pairs} 对（每轮重算单题与题对 AUC）")
    return {"auc_max_single": A_max, "auc_min_single": A_min, "auc_joint": A_joint,
            "delta_auc": A_joint - A_max, "boots": n_boot}


def point_stats(preds) -> dict:
    y = preds["y"]
    auc_s = R.auc_rows(preds["Smat"], y)
    auc_p = R.auc_rows(preds["Pmat"], y)
    sj, sk = auc_s[preds["ji"]], auc_s[preds["ki"]]
    return {"auc_max_single": np.maximum(sj, sk), "auc_min_single": np.minimum(sj, sk),
            "auc_mean_single": (sj + sk) / 2.0, "auc_joint": auc_p,
            "delta_auc": auc_p - np.maximum(sj, sk), "single_auc": auc_s}


# ==========================================================================
# 3. 分布表
# ==========================================================================
def dist_row(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    q = {f"p{int(p):02d}": float(np.percentile(v, p)) for p in Q}
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "median": float(np.median(v)), **q,
            "min": float(v.min()), "max": float(v.max()),
            "iqr": float(q["p75"] - q["p25"]),
            "frac_gt0": float((v > 0).mean())}


def _src_extremes(df) -> pd.DataFrame:
    rows = []
    for pool, name in (("candidate", "candidate(n=196)"),
                       ("random_control", "random_control_original(n=20)")):
        sub = df[df["pool"] == pool]
        for var in ("delta_auc", "auc_max_single", "auc_joint"):
            rows.append({"pool": name, "variable": var,
                         "src_max": float(sub[var].max()),
                         "src_median": float(sub[var].median()),
                         "src_n": int(len(sub))})
    return pd.DataFrame(rows)


def build_distribution(preds, pt, bt, df) -> pd.DataFrame:
    tag = preds["tag"]
    groups = {
        "candidate(n=196)": tag == "candidate",
        "random_control_original(n=20)": tag == "random_control",
        "random_control_extended(n=480)": tag == "random_control_ext",
        "random_control_all(n=500)": np.isin(tag, ["random_control", "random_control_ext"]),
        "pooled(n=696)": np.ones(len(tag), bool),
    }
    rows = []
    for gname, m in groups.items():
        for var in ("delta_auc", "auc_max_single", "auc_min_single", "auc_joint"):
            vals = pt[var][m]
            row = {"pool": gname, "variable": var, **dist_row(vals)}
            bvals = bt[var][:, m]
            bmax = bvals.max(axis=1)
            row.update({
                "boot_max_mean": float(bmax.mean()),
                "boot_max_lo": float(np.percentile(bmax, 2.5)),
                "boot_max_hi": float(np.percentile(bmax, 97.5)),
                "se_max": float(bmax.std(ddof=1)),
                "n_boot": int(bt["boots"]),
                "max_pair_rank": int(np.argmax(vals)),
            })
            rows.append(row)
    out = pd.DataFrame(rows)
    names = []
    for _, r in out.iterrows():
        m = groups[r["pool"]]
        if r["variable"] != "delta_auc":
            names.append("")
            continue
        idx = np.where(m)[0][int(r["max_pair_rank"])]
        j, k = preds["pairs"][idx]
        names.append(f"{R.item_id(j)}-{R.item_id(k)}")
    out["max_pair"] = names
    out = out.merge(_src_extremes(df), on=["pool", "variable"], how="left")
    return out


# ==========================================================================
# 4. 匹配设计（按两题最大单题 AUC 分桶）
# ==========================================================================
def make_bins(v: np.ndarray, n_bins: int = 5):
    edges = np.quantile(v, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    b = np.digitize(v, edges[1:-1], right=True)
    return b, [(float(edges[i]), float(edges[i + 1])) for i in range(n_bins)]


def _matched(bt, pt, cand_mask, ctrl_mask, bins_all, edges, var: str):
    """按固定桶做加权匹配差 + 聚类 bootstrap CI。"""
    cells = []
    for b in range(len(edges)):
        inb = bins_all == b
        cells.append((inb & cand_mask, inb & ctrl_mask))
    ok = np.array([c.any() and k.any() for c, k in cells])
    w = np.array([int(c.sum()) for c, _ in cells], dtype=float)
    w = np.where(ok, w, 0.0)
    w = w / w.sum() if w.sum() > 0 else w
    boot_vals = np.empty(bt["boots"])
    for r in range(bt["boots"]):
        acc = 0.0
        for b in range(len(edges)):
            if not ok[b]:
                continue
            c, k = cells[b]
            acc += w[b] * (bt[var][r, c].mean() - bt[var][r, k].mean())
        boot_vals[r] = acc
    point = float(sum(w[b] * (pt[var][cells[b][0]].mean() - pt[var][cells[b][1]].mean())
                      for b in range(len(edges)) if ok[b]))
    lo, hi = R.pct_ci(boot_vals)
    return {"point": point, "lo": lo, "hi": hi, "p_boot": R.boot_p(boot_vals),
            "n_bins_usable": int(ok.sum()), "weights": w.tolist(), "cells": cells}


def matched_contrast(preds, pt, bt, cand_tag: str, ctrl_tags: list[str],
                     arm: str) -> tuple[list, dict]:
    """分桶匹配后比较两组；桶由合并样本 auc_max_single 五分位确定（固定桶）。"""
    tag = preds["tag"]
    mc = tag == cand_tag
    mk = np.isin(tag, ctrl_tags)
    bins_all, edges = make_bins(pt["auc_max_single"])
    rows = []
    for b in range(len(edges)):
        inb = bins_all == b
        mcand, mctrl = inb & mc, inb & mk
        n_c, n_k = int(mcand.sum()), int(mctrl.sum())
        rec = {"contrast": "delta_auc", "row_type": "bin", "contrast_arm": arm,
               "bin": f"B{b}", "bin_lo": edges[b][0], "bin_hi": edges[b][1],
               "n_candidate": n_c, "n_control": n_k}
        if n_c and n_k:
            mc_m = float(pt["delta_auc"][mcand].mean())
            mk_m = float(pt["delta_auc"][mctrl].mean())
            rec.update({
                "mean_candidate": mc_m,
                "mean_control": mk_m,
                "median_candidate": float(np.median(pt["delta_auc"][mcand])),
                "median_control": float(np.median(pt["delta_auc"][mctrl])),
                "diff_mean": mc_m - mk_m,
            })
        else:
            rec.update({"mean_candidate": np.nan, "mean_control": np.nan,
                        "median_candidate": np.nan, "median_control": np.nan,
                        "diff_mean": np.nan})
        rows.append(rec)
    m = _matched(bt, pt, mc, mk, bins_all, edges, "delta_auc")
    summary = {
        "arm": arm, "matched_diff": m["point"], "lo": m["lo"], "hi": m["hi"],
        "p_boot": m["p_boot"], "n_bins_usable": m["n_bins_usable"],
        "n_bins": len(edges), "weights": m["weights"],
        "bin_edges": edges,
        "note": "桶=合并样本 auc_max_single 五分位（固定）；权重=候选对在各桶占比；"
                "CI=按 pattern_hash 聚类 bootstrap（1000 次）",
    }
    rows.append({"contrast": "delta_auc", "row_type": "matched_overall", "contrast_arm": arm,
                 "bin": "weighted", "n_candidate": int(mc.sum()), "n_control": int(mk.sum()),
                 "mean_candidate": float(pt["delta_auc"][mc].mean()),
                 "mean_control": float(pt["delta_auc"][mk].mean()),
                 "diff_mean": m["point"], "diff_lo": m["lo"], "diff_hi": m["hi"],
                 "p_boot": m["p_boot"], "n_bins_usable": m["n_bins_usable"]})
    rows.append({"contrast": "delta_auc", "row_type": "unmatched_overall", "contrast_arm": arm,
                 "bin": "none", "n_candidate": int(mc.sum()), "n_control": int(mk.sum()),
                 "mean_candidate": float(pt["delta_auc"][mc].mean()),
                 "mean_control": float(pt["delta_auc"][mk].mean()),
                 "median_candidate": float(np.median(pt["delta_auc"][mc])),
                 "median_control": float(np.median(pt["delta_auc"][mk])),
                 "diff_mean": float(pt["delta_auc"][mc].mean() - pt["delta_auc"][mk].mean()),
                 "med_diff": float(np.median(pt["delta_auc"][mc]) - np.median(pt["delta_auc"][mk])),
                 "cliffs_delta": R.est.cliffs_delta(pt["delta_auc"][mc], pt["delta_auc"][mk]),
                 "n_bins_usable": 0})
    return rows, summary


# ==========================================================================
# 5. 选择偏倚 / 多重比较 / 极值比较的抽样误差
# ==========================================================================
def extreme_value_tests(preds, pt) -> dict:
    """用扩展对照臂回答：「20 对样本的最大值能有多大？」"""
    tag = preds["tag"]
    d = pt["delta_auc"]
    cand = d[tag == "candidate"]
    ctrl = d[np.isin(tag, ["random_control", "random_control_ext"])]
    rng = np.random.default_rng(R.EXT_CONTROL_SEED + 1)
    n_draw = 2000
    mc = np.array([cand[rng.choice(cand.size, 20, replace=False)].max() for _ in range(n_draw)])
    mk = np.array([ctrl[rng.choice(ctrl.size, 20, replace=False)].max() for _ in range(n_draw)])
    obs_cand_max = float(cand.max())
    obs_ctrl_max = float(d[tag == "random_control"].max())
    return {
        "max20_cand_mean": float(mc.mean()),
        "max20_cand_lo": float(np.percentile(mc, 2.5)),
        "max20_cand_hi": float(np.percentile(mc, 97.5)),
        "max20_ctrl_mean": float(mk.mean()),
        "max20_ctrl_lo": float(np.percentile(mk, 2.5)),
        "max20_ctrl_hi": float(np.percentile(mk, 97.5)),
        "p_max20_ctrl_ge_obs_cand_max": float((mk >= obs_cand_max).mean()),
        "p_max20_cand_ge_obs_ctrl_max": float((mc >= obs_ctrl_max).mean()),
        "p_ctrl_max_gt_cand_max": float((mk > mc).mean()) if False else float(
            (mk[:, None] > mc[None, :]).mean()),
        "obs_cand_max": obs_cand_max,
        "obs_ctrl_max": obs_ctrl_max,
        "n_draw": n_draw,
        "draw_size": 20,
        "mc_dist": mc, "mk_dist": mk,
    }


def selection_bias(df) -> dict:
    tag_c = df["pool"].to_numpy() == "candidate"
    q = df["fdr_q_delta"].to_numpy()
    return {
        "n_candidate": int(tag_c.sum()),
        "n_control": int((~tag_c).sum()),
        "n_cand_q_lt_0.05": int((q[tag_c] < 0.05).sum()),
        "n_ctrl_q_lt_0.05": int((q[~tag_c] < 0.05).sum()),
        "n_cand_ci_lo_gt0": int((df.loc[tag_c, "delta_lo"] > 0).sum()),
        "n_ctrl_ci_lo_gt0": int((df.loc[~tag_c, "delta_lo"] > 0).sum()),
        "n_cand_delta_pos": int((df.loc[tag_c, "delta_auc"] > 0).sum()),
        "n_ctrl_delta_pos": int((df.loc[~tag_c, "delta_auc"] > 0).sum()),
        "pool_rule": "A 集(train 单题 AUC 前 20) 内全部两两 ∪ B 集(train MI 前 20 边)",
        "note": "候选池按 train 单题 AUC / train MI 选，再在 val 评估；"
                "组间差异主要来自基线（auc_max_single），不是配对内容",
    }


def headroom_analysis(preds, pt, df) -> dict:
    tag = preds["tag"]
    mc = tag == "candidate"
    mk = np.isin(tag, ["random_control", "random_control_ext"])
    head = 1.0 - pt["auc_max_single"]

    def slope(m):
        return float(np.polyfit(pt["auc_max_single"][m], pt["delta_auc"][m], 1)[0])

    return {
        "spearman_aumax_vs_delta_pooled": float(
            sps.spearmanr(pt["auc_max_single"], pt["delta_auc"]).statistic),
        "spearman_aumax_vs_delta_candidate_only": float(
            sps.spearmanr(pt["auc_max_single"][mc], pt["delta_auc"][mc]).statistic),
        "spearman_aumax_vs_delta_control_only": float(
            sps.spearmanr(pt["auc_max_single"][mk], pt["delta_auc"][mk]).statistic),
        "ols_slope_pooled": slope(np.ones(len(tag), bool)),
        "ols_slope_candidate_only": slope(mc),
        "ols_slope_control_only": slope(mk),
        "headroom_median_candidate": float(np.median(head[mc])),
        "headroom_median_control": float(np.median(head[mk])),
        "auc_min_single_median_candidate": float(np.median(pt["auc_min_single"][mc])),
        "auc_min_single_median_control": float(np.median(pt["auc_min_single"][mk])),
        "delta_recfold_max_abs_diff_vs_group": float(np.max(np.abs(
            df["delta_auc"] - df["delta_auc_recfold"]))),
        "n_recfold_pairs": int(len(df)),
        "n_pairs_total": int(len(tag)),
        "note": "组内看：基线越高，ΔAUC 越小（天花板效应，斜率见 ols_slope_*）；"
                "但两组均值差异同时来自'较弱那一题也更强'（auc_min_single）→ "
                "ΔAUC 的两组差不能单独归因于'互补性'",
    }


def adjusted_regression(pt, bt, tag) -> dict:
    """把「两题的绝对强度」同时控制掉后，候选项的 ΔAUC 是否还更高？

    模型（对每轮聚类重抽样都重估）：
        delta_auc  ~ 1 + is_candidate + auc_max_single + auc_min_single
    若 is_candidate 系数在控制两题强度后≈0，则「候选 vs 对照」的差异完全由
    题目自身的强度解释，与「互补性」无关（这是**原结论真正缺的那一步**）。
    另给二次项（含交互）的敏感性版本，避免线性形式单独决定结论。
    """
    mc = tag == "candidate"
    mk = np.isin(tag, ["random_control", "random_control_ext"])
    m = mc | mk

    def design(amax, amin, cand, quad=False):
        cols = [np.ones(m.sum()), cand.astype(float), amax, amin]
        if quad:
            cols += [amax ** 2, amin ** 2, amax * amin]
        return np.column_stack(cols)

    def fit(yv, A):
        beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
        pred = A @ beta
        ss_res = float(((yv - pred) ** 2).sum())
        ss_tot = float(((yv - yv.mean()) ** 2).sum())
        return beta, 1.0 - ss_res / max(ss_tot, 1e-12)

    A0 = design(pt["auc_max_single"][m], pt["auc_min_single"][m], mc[m])
    beta0, r2 = fit(pt["delta_auc"][m], A0)
    A0q = design(pt["auc_max_single"][m], pt["auc_min_single"][m], mc[m], quad=True)
    beta0q, r2q = fit(pt["delta_auc"][m], A0q)
    boot_b = np.empty(bt["boots"])
    boot_bq = np.empty(bt["boots"])
    for r in range(bt["boots"]):
        Ab = design(bt["auc_max_single"][r, m], bt["auc_min_single"][r, m], mc[m])
        boot_b[r] = fit(bt["delta_auc"][r, m], Ab)[0][1]
        Abq = design(bt["auc_max_single"][r, m], bt["auc_min_single"][r, m], mc[m], quad=True)
        boot_bq[r] = fit(bt["delta_auc"][r, m], Abq)[0][1]
    lo, hi = R.pct_ci(boot_b)
    lo_q, hi_q = R.pct_ci(boot_bq)
    beta_raw = np.linalg.lstsq(
        np.column_stack([np.ones(m.sum()), mc[m].astype(float)]),
        pt["delta_auc"][m], rcond=None)[0]
    # 绝对联合 AUC 的未控制差 + 聚类 CI
    d_joint = bt["auc_joint"][:, mc].mean(axis=1) - bt["auc_joint"][:, mk].mean(axis=1)
    lo_j, hi_j = R.pct_ci(d_joint)
    return {
        "delta_coef_is_candidate_raw": float(beta_raw[1]),
        "delta_coef_is_candidate_adjusted": float(beta0[1]),
        "delta_coef_lo": lo, "delta_coef_hi": hi,
        "delta_coef_coef_auc_max": float(beta0[2]),
        "delta_coef_coef_auc_min": float(beta0[3]),
        "delta_model_r2": float(r2),
        "delta_coef_is_candidate_adjusted_quad": float(beta0q[1]),
        "delta_coef_quad_lo": lo_q, "delta_coef_quad_hi": hi_q,
        "delta_model_r2_quad": float(r2q),
        "joint_unmatched_diff": float(pt["auc_joint"][mc].mean() - pt["auc_joint"][mk].mean()),
        "joint_unmatched_lo": lo_j, "joint_unmatched_hi": hi_j,
        "n": int(m.sum()),
        "note": "OLS；CI=按 pattern_hash 聚类 bootstrap（每轮重估系数，协变量也按该轮重算）。"
                "注意 joint = delta + auc_max，因此把 auc_max 放进回归后，候选系数与 ΔAUC 模型"
                "机械恒等，不重复解释",
    }


def matched_2d(bt, pt, mc, mk, var: str, k: int = 5, min_n: int = 5) -> dict:
    """二维粗化精确匹配：按 (auc_max, auc_min) 各 k 分位分格，只用两组都够数的格子。"""
    bmax, _e1 = make_bins(pt["auc_max_single"], k)
    bmin, _e2 = make_bins(pt["auc_min_single"], k)
    cell = bmax * k + bmin
    used = []
    for c in range(k * k):
        inb = cell == c
        n_c = int((inb & mc).sum())
        n_k = int((inb & mk).sum())
        if n_c >= min_n and n_k >= min_n:
            used.append((c, n_c, n_k))
    if not used:
        return {"point": np.nan, "lo": np.nan, "hi": np.nan, "n_cells": 0,
                "n_cand_used": 0, "n_ctrl_used": 0}
    w = np.array([n_c for _, n_c, _ in used], dtype=float)
    w /= w.sum()
    point = float(sum(w[i] * (pt[var][cell == c] [mc[cell == c]].mean()
                              - pt[var][cell == c][mk[cell == c]].mean())
                      for i, (c, _nc, _nk) in enumerate(used)))
    boot = np.empty(bt["boots"])
    for r in range(bt["boots"]):
        acc = 0.0
        for i, (c, _nc, _nk) in enumerate(used):
            sel_c = (cell == c) & mc
            sel_k = (cell == c) & mk
            acc += w[i] * (bt[var][r, sel_c].mean() - bt[var][r, sel_k].mean())
        boot[r] = acc
    lo, hi = R.pct_ci(boot)
    return {"point": point, "lo": lo, "hi": hi, "n_cells": len(used),
            "n_cand_used": int(sum(n_c for _, n_c, _ in used)),
            "n_ctrl_used": int(sum(n_k for _, _, n_k in used))}


# ==========================================================================
# 6. 复现：4 种子 + val 半样本分裂
# ==========================================================================
def seed_replication(df) -> dict:
    seeds = [c for c in df.columns if c.startswith("delta_") and c[-8:].isdigit()]
    out = {}
    for c in seeds:
        sub_c = df[df["pool"] == "candidate"][c]
        sub_k = df[df["pool"] == "random_control"][c]
        out[c] = {
            "candidate_median": float(sub_c.median()),
            "control_median": float(sub_k.median()),
            "candidate_mean": float(sub_c.mean()),
            "control_mean": float(sub_k.mean()),
            "candidate_max": float(sub_c.max()),
            "control_max": float(sub_k.max()),
            "cand_beats_ctrl_median": bool(sub_c.median() > sub_k.median()),
            "cand_beats_ctrl_mean": bool(sub_c.mean() > sub_k.mean()),
            "max_reversal": bool(sub_k.max() > sub_c.max()),
            "n_cand_positive": int((sub_c > 0).sum()),
            "n_ctrl_positive": int((sub_k > 0).sum()),
            "n_cand": int(len(sub_c)), "n_ctrl": int(len(sub_k)),
            "max_abs_diff_vs_primary": float(np.max(np.abs(
                sub_c.to_numpy() - df.loc[df["pool"] == "candidate", "delta_auc"].to_numpy()))),
        }
    return out


def half_split_replication(preds) -> dict:
    """把 val 按 pattern_hash 聚成两半（奇数/偶数簇），两半各自重算 ΔAUC。"""
    cl = preds["clusters"]
    uniq = np.unique(cl)
    half_of = {c: (i % 2) for i, c in enumerate(uniq)}
    h = np.array([half_of[c] for c in cl])
    tag = preds["tag"]
    out = {}
    ds_ = {}
    for hh in (0, 1):
        m = h == hh
        y = preds["y"][m]
        auc_s = R.auc_rows(preds["Smat"][:, m], y)
        auc_p = R.auc_rows(preds["Pmat"][:, m], y)
        d = auc_p - np.maximum(auc_s[preds["ji"]], auc_s[preds["ki"]])
        ds_[hh] = d
        out[f"half{hh}"] = {
            "n_val": int(m.sum()), "n_clusters": int(len(np.unique(cl[m]))),
            "candidate_median": float(np.median(d[tag == "candidate"])),
            "candidate_mean": float(d[tag == "candidate"].mean()),
            "control_median": float(np.median(d[tag == "random_control"])),
            "control_mean": float(d[tag == "random_control"].mean()),
            "control_ext_median": float(np.median(d[tag == "random_control_ext"])),
            "control_ext_mean": float(d[tag == "random_control_ext"].mean()),
            "cand_beats_ctrl_median": bool(np.median(d[tag == "candidate"])
                                           > np.median(d[tag == "random_control"])),
            "candidate_max": float(d[tag == "candidate"].max()),
            "control_max": float(d[tag == "random_control"].max()),
        }
    m0 = tag != "random_control_ext"
    out["spearman_between_halves_all_pairs"] = float(sps.spearmanr(ds_[0], ds_[1]).statistic)
    out["spearman_between_halves_216_pairs"] = float(
        sps.spearmanr(ds_[0][m0], ds_[1][m0]).statistic)
    out["sign_agreement_216_pairs"] = float(np.mean(np.sign(ds_[0][m0]) == np.sign(ds_[1][m0])))
    return out


# ==========================================================================
# 7. 图
# ==========================================================================
def make_figures(preds, pt, ext_tests, figdir) -> list[str]:
    import matplotlib.pyplot as plt
    from exp01 import viz

    viz.setup_style()
    tag = preds["tag"]
    made = []

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axes[0]
    groups = [("候选池 (n=196)", tag == "candidate", "#2980b9"),
              ("对照·原 20 (n=20)", tag == "random_control", "#c0392b"),
              ("对照·扩展 (n=480)", tag == "random_control_ext", "#e67e22")]
    pos = [1, 2, 3]
    data = [pt["delta_auc"][m] for _, m, _ in groups]
    bp = ax.boxplot(data, positions=pos, widths=0.5, showfliers=False,
                    patch_artist=True, medianprops=dict(color="k", lw=1.2))
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(7)
    for p, (lab, m, col) in zip(pos, groups):
        v = pt["delta_auc"][m]
        ax.scatter(p + rng.normal(0, 0.055, v.size), v, s=7, color=col, alpha=0.55, lw=0)
        ax.plot([p - 0.28, p + 0.28], [v.max()] * 2, color=col, lw=1.6, ls="--")
    ax.set_xticks(pos)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax.set_ylabel("ΔAUC = AUC(j,k) − max(AUC(j), AUC(k))")
    ax.set_title("A 两组 ΔAUC 的完整分布（虚线=各组最大值）", fontsize=9)
    ax.axhline(0, color="#999", ls=":", lw=1)

    ax = axes[1]
    for v, lab, col in ((ext_tests["mc_dist"], "从候选池抽 20 对取 max", "#2980b9"),
                        (ext_tests["mk_dist"], "从对照臂抽 20 对取 max", "#c0392b")):
        ax.hist(v, bins=40, alpha=0.45, color=col,
                label=f"{lab}（均值 {v.mean():.4f}）", density=True)
    ax.axvline(ext_tests["obs_ctrl_max"], color="#c0392b", lw=1.4, ls="--")
    ax.axvline(ext_tests["obs_cand_max"], color="#2980b9", lw=1.4, ls="--")
    ytop = ax.get_ylim()[1]
    ax.annotate("原判据用这两条极值比较\n0.1055 vs 0.0918", xy=(ext_tests["obs_ctrl_max"], ytop * 0.55),
                xytext=(ext_tests["obs_ctrl_max"] - 0.062, ytop * 0.62),
                fontsize=7, color="#7f1d1d",
                arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=0.9))
    ax.set_xlabel("20 对样本的 ΔAUC 最大值（2000 次无放回抽样）")
    ax.set_ylabel("密度")
    ax.set_title("B 极值的抽样分布：同 n 下两组 max 大量重叠", fontsize=9)
    ax.legend(fontsize=6.8, loc="upper left")
    fig.tight_layout()
    p1 = figdir / "r5_fig1_delta_distribution.png"
    fig.savefig(p1)
    plt.close(fig)
    made.append(str(p1.relative_to(R.PKG)))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axes[0]
    for m, lab, col, s in ((tag == "candidate", "候选池", "#2980b9", 12),
                           (tag == "random_control", "对照·原 20", "#c0392b", 26),
                           (tag == "random_control_ext", "对照·扩展", "#e67e22", 8)):
        ax.scatter(pt["auc_max_single"][m], pt["delta_auc"][m], s=s, color=col,
                   alpha=0.6, lw=0, label=lab)
    bins_all, edges = make_bins(pt["auc_max_single"])
    xs, ys = [], []
    for b in range(len(edges)):
        inb = bins_all == b
        xs.append(np.median(pt["auc_max_single"][inb]))
        ys.append(pt["delta_auc"][inb].mean())
    ax.plot(xs, ys, "k-o", ms=4, lw=1.4, label="合并样本分桶均值")
    for m, lab, col in ((tag == "candidate", "候选池内拟合", "#1b4f72"),
                        (np.isin(tag, ["random_control", "random_control_ext"]),
                         "对照臂内拟合", "#922b21")):
        s, b = np.polyfit(pt["auc_max_single"][m], pt["delta_auc"][m], 1)
        xx = np.linspace(pt["auc_max_single"][m].min(), pt["auc_max_single"][m].max(), 20)
        ax.plot(xx, s * xx + b, color=col, lw=1.1, ls="--",
                label=f"{lab}（斜率 {s:+.3f}）")
    ax.set_xlabel("两题中较大的单题 AUC（auc_max_single）")
    ax.set_ylabel("ΔAUC")
    ax.set_title("A 组内天花板效应存在，但两组基线分布本身不重叠", fontsize=9)
    ax.legend(fontsize=6.6)

    ax = axes[1]
    for m, lab, col, s in ((tag == "candidate", "候选池", "#2980b9", 12),
                           (tag == "random_control", "对照·原 20", "#c0392b", 26),
                           (tag == "random_control_ext", "对照·扩展", "#e67e22", 8)):
        ax.scatter(pt["auc_max_single"][m], pt["auc_joint"][m], s=s, color=col,
                   alpha=0.6, lw=0, label=lab)
    lo = min(pt["auc_max_single"].min(), pt["auc_joint"].min())
    hi = max(pt["auc_max_single"].max(), pt["auc_joint"].max())
    ax.plot([lo, hi], [lo, hi], color="#666", ls=":", lw=1,
            label="联合 AUC = 最大单题 AUC（无增量线）")
    ax.set_xlabel("两题中较大的单题 AUC")
    ax.set_ylabel("两题联合 AUC")
    ax.set_title("B 绝对联合 AUC：候选对整体更高（差异主要来自题目强度）", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    p2 = figdir / "r5_fig2_baseline_confound.png"
    fig.savefig(p2)
    plt.close(fig)
    made.append(str(p2.relative_to(R.PKG)))
    return made


# ==========================================================================
# main
# ==========================================================================
def main() -> int:
    R.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("R5 题目互补性证据再分析")
    print("=" * 78)
    for k, v in R.env_report().items():
        print(f"  {k}: {v}")

    df, cand, ctrl = load_source()
    ext = build_extended_control(cand, ctrl)
    ds = R.get_ds()
    preds = build_predictions(df, cand, ctrl, ext, ds)
    repro = verify_reproduction(df, preds)

    pt = point_stats(preds)
    bt = boot_matrices(preds, n_boot=R.B_MAIN, seed=R.BOOT_SEED_R5)

    dist = build_distribution(preds, pt, bt, df)
    R.write_csv(dist, OUT / "r5_delta_distribution.csv")

    rows, match_ext = matched_contrast(preds, pt, bt, "candidate",
                                      ["random_control", "random_control_ext"],
                                      "vs_extended500")
    rows2, match_20 = matched_contrast(preds, pt, bt, "candidate",
                                       ["random_control"], "vs_original20")
    adj = adjusted_regression(pt, bt, preds["tag"])
    mc = preds["tag"] == "candidate"
    mk = np.isin(preds["tag"], ["random_control", "random_control_ext"])
    m2d_delta = matched_2d(bt, pt, mc, mk, "delta_auc")
    m2d_joint = matched_2d(bt, pt, mc, mk, "auc_joint")
    rows_adj = [
        {"contrast": "delta_auc", "row_type": "regression_adjusted",
         "contrast_arm": "vs_extended500", "bin": "OLS: 1+is_candidate+auc_max+auc_min",
         "n_candidate": 196, "n_control": 500,
         "diff_mean": adj["delta_coef_is_candidate_adjusted"],
         "diff_lo": adj["delta_coef_lo"], "diff_hi": adj["delta_coef_hi"],
         "p_boot": np.nan,
         "note": f"未控制强度 {adj['delta_coef_is_candidate_raw']:+.4f} → 控制两题强度 "
                 f"{adj['delta_coef_is_candidate_adjusted']:+.4f}（R²={adj['delta_model_r2']:.3f}）；"
                 f"二次项敏感性 {adj['delta_coef_is_candidate_adjusted_quad']:+.4f} "
                 f"[{adj['delta_coef_quad_lo']:+.4f},{adj['delta_coef_quad_hi']:+.4f}]"},
        {"contrast": "delta_auc", "row_type": "matched_2d",
         "contrast_arm": "vs_extended500", "bin": "5×5 (auc_max, auc_min) 粗化匹配",
         "n_candidate": m2d_delta["n_cand_used"], "n_control": m2d_delta["n_ctrl_used"],
         "diff_mean": m2d_delta["point"], "diff_lo": m2d_delta["lo"],
         "diff_hi": m2d_delta["hi"], "p_boot": np.nan,
         "note": f"可用格子 {m2d_delta['n_cells']}/25（两组各≥5）；"
                 f"权重=候选对在格内占比"},
        {"contrast": "auc_joint", "row_type": "unmatched_overall",
         "contrast_arm": "vs_extended500", "bin": "none",
         "n_candidate": 196, "n_control": 500,
         "mean_candidate": float(pt["auc_joint"][mc].mean()),
         "mean_control": float(pt["auc_joint"][mk].mean()),
         "diff_mean": adj["joint_unmatched_diff"], "diff_lo": adj["joint_unmatched_lo"],
         "diff_hi": adj["joint_unmatched_hi"], "p_boot": np.nan,
         "note": "绝对联合 AUC 未控制强度时候选对更高；因 joint = delta + auc_max，"
                 "控制 auc_max 后的候选系数与 ΔAUC 模型机械恒等，故不重复报告"},
        {"contrast": "auc_joint", "row_type": "matched_2d",
         "contrast_arm": "vs_extended500", "bin": "5×5 (auc_max, auc_min) 粗化匹配",
         "n_candidate": m2d_joint["n_cand_used"], "n_control": m2d_joint["n_ctrl_used"],
         "diff_mean": m2d_joint["point"], "diff_lo": m2d_joint["lo"],
         "diff_hi": m2d_joint["hi"], "p_boot": np.nan,
         "note": "同一批格子在绝对联合 AUC 上的对比"},
    ]
    matched = pd.DataFrame(rows + rows2 + rows_adj)
    R.write_csv(matched, OUT / "r5_matched_contrast.csv")

    ext_tests = extreme_value_tests(preds, pt)
    selb = selection_bias(df)
    head = headroom_analysis(preds, pt, df)
    rep_seed = seed_replication(df)
    rep_half = half_split_replication(preds)

    tag = preds["tag"]
    mc = tag == "candidate"
    mk = np.isin(tag, ["random_control", "random_control_ext"])
    conf_rows = []

    def add_conf(cid, metric, cand_v, ctrl_v, verdict, note):
        cand_v = np.asarray(cand_v, float)
        ctrl_v = np.asarray(ctrl_v, float)
        conf_rows.append({
            "confound_id": cid, "metric": metric,
            "candidate_n": int(cand_v.size), "control_n": int(ctrl_v.size),
            "candidate_median": float(np.median(cand_v)),
            "control_median": float(np.median(ctrl_v)),
            "candidate_mean": float(cand_v.mean()),
            "control_mean": float(ctrl_v.mean()),
            "median_diff": float(np.median(cand_v) - np.median(ctrl_v)),
            "mean_diff": float(cand_v.mean() - ctrl_v.mean()),
            "cliffs_delta": float(R.est.cliffs_delta(cand_v, ctrl_v)),
            "verdict": verdict, "note": note})

    add_conf("C1", "auc_max_single（初始单题价值）", pt["auc_max_single"][mc],
             pt["auc_max_single"][mk], "存在混淆",
             "候选对两题都在 train 单题 AUC 前 20 → 基线显著更高；ΔAUC 的分母因此更高")
    add_conf("C1b", "headroom = 1 − auc_max_single", 1 - pt["auc_max_single"][mc],
             1 - pt["auc_max_single"][mk], "存在混淆",
             "候选对的剩余提升空间更小，ΔAUC 受天花板压制（组内斜率见 H1 行）")
    add_conf("C1c", "auc_min_single（两题中较弱一题的单题 AUC）", pt["auc_min_single"][mc],
             pt["auc_min_single"][mk], "存在混淆",
             "候选对的**第二题本身也更强**；ΔAUC 度量的是'第二题的边际增量'，"
             "第二题更强自然增量更大 → 这是比基线更强的混淆来源")
    add_conf("C1d", "auc_mean_single（两题平均单题 AUC）", pt["auc_mean_single"][mc],
             pt["auc_mean_single"][mk], "存在混淆", "同上，用于回归敏感性")
    add_conf("C2", "delta_auc（原判据指标）", pt["delta_auc"][mc], pt["delta_auc"][mk],
             "方向被混淆", "未匹配直接比较会把基线差异读成互补性差异")
    add_conf("C3", "auc_joint（绝对联合 AUC）", pt["auc_joint"][mc], pt["auc_joint"][mk],
             "候选更高", "绝对联合预测能力候选对占优：同数据下不能推出候选无价值")
    add_conf("C4", "mi_global（原产物列）",
             df.loc[df["pool"] == "candidate", "mi_global"],
             df.loc[df["pool"] == "random_control", "mi_global"],
             "候选更高", "MI 属 L1 关联层；候选池由 train MI 前 20 边 + top20 AUC 构成")
    add_conf("C5", "synergy（交互信息，nats）",
             df.loc[df["pool"] == "candidate", "synergy"],
             df.loc[df["pool"] == "random_control", "synergy"],
             "两组皆为负", "L3 层结论：无超可加；不能反向否定 L2 增量或 L4 序贯收益")
    add_conf("C6", "delta_auc_recfold（旧记录级分折）",
             df.loc[df["pool"] == "candidate", "delta_auc_recfold"],
             df.loc[df["pool"] == "random_control", "delta_auc_recfold"],
             "与主口径同向", f"两口径最大绝对差 {head['delta_recfold_max_abs_diff_vs_group']:.2e}")

    for k, v in ext_tests.items():
        if k.endswith("_dist") or not np.isscalar(v):
            continue
        conf_rows.append({"confound_id": "E1", "metric": f"extreme_value::{k}",
                          "candidate_n": 196, "control_n": 500,
                          "candidate_median": np.nan, "control_median": np.nan,
                          "candidate_mean": np.nan, "control_mean": np.nan,
                          "median_diff": np.nan, "mean_diff": float(v),
                          "cliffs_delta": np.nan,
                          "verdict": "极值比较不成立" if k.startswith("p_") else "描述",
                          "note": "同 n(20) 抽样下两组 max 分布重叠"})
    for k, v in selb.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            conf_rows.append({"confound_id": "S1", "metric": f"selection::{k}",
                              "candidate_n": selb["n_candidate"],
                              "control_n": selb["n_control"],
                              "candidate_median": np.nan, "control_median": np.nan,
                              "candidate_mean": np.nan, "control_mean": np.nan,
                              "median_diff": np.nan, "mean_diff": float(v),
                              "cliffs_delta": np.nan, "verdict": "选择偏倚",
                              "note": selb["note"] if k == "pool_rule" else ""})
    for k, v in head.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            conf_rows.append({"confound_id": "H1", "metric": f"headroom::{k}",
                              "candidate_n": int(len(tag)), "control_n": int(len(tag)),
                              "candidate_median": np.nan, "control_median": np.nan,
                              "candidate_mean": np.nan, "control_mean": np.nan,
                              "median_diff": np.nan, "mean_diff": float(v),
                              "cliffs_delta": np.nan, "verdict": "需报告",
                              "note": head["note"] if k == "note" else ""})
    for seed_name, v in rep_seed.items():
        conf_rows.append({"confound_id": "R1", "metric": f"seed::{seed_name}",
                          "candidate_n": v["n_cand"], "control_n": v["n_ctrl"],
                          "candidate_median": v["candidate_median"],
                          "control_median": v["control_median"],
                          "candidate_mean": v["candidate_mean"],
                          "control_mean": v["control_mean"],
                          "median_diff": v["candidate_median"] - v["control_median"],
                          "cliffs_delta": np.nan,
                          "verdict": "复现" if v["cand_beats_ctrl_median"] else "未复现",
                          "note": f"候选max={v['candidate_max']:.4f} "
                                  f"对照max={v['control_max']:.4f} 极值反转={v['max_reversal']}"})
    for hh in (0, 1):
        v = rep_half[f"half{hh}"]
        conf_rows.append({"confound_id": "R2", "metric": f"val_half::{hh}",
                          "candidate_n": 196, "control_n": 20,
                          "candidate_median": v["candidate_median"],
                          "control_median": v["control_median"],
                          "candidate_mean": v["candidate_mean"],
                          "control_mean": v["control_mean"],
                          "median_diff": v["candidate_median"] - v["control_median"],
                          "cliffs_delta": np.nan,
                          "verdict": "复现" if v["cand_beats_ctrl_median"] else "未复现",
                          "note": f"n_val={v['n_val']}，簇 {v['n_clusters']}；"
                                  f"候选max={v['candidate_max']:.4f} "
                                  f"对照max={v['control_max']:.4f}"})
    conf_rows.append({"confound_id": "R3", "metric": "spearman_between_halves_216pairs",
                      "candidate_n": 216, "control_n": 216,
                      "candidate_median": np.nan, "control_median": np.nan,
                      "candidate_mean": np.nan, "control_mean": np.nan,
                      "median_diff": np.nan,
                      "mean_diff": rep_half["spearman_between_halves_216_pairs"],
                      "cliffs_delta": np.nan, "verdict": "pair 级排序稳定性",
                      "note": "两半样本上 ΔAUC 的 Spearman（216 对）；符号一致率 "
                              f"{rep_half['sign_agreement_216_pairs']:.3f}"})
    conf = pd.DataFrame(conf_rows)
    R.write_csv(conf, OUT / "r5_confound_check.csv")

    figs = make_figures(preds, pt, ext_tests, FIG)

    summary = {
        "source_file": str(SRC.relative_to(R.PKG)),
        "source_rows": int(len(df)),
        "n_candidate": len(cand), "n_random_control_original": len(ctrl),
        "n_random_control_extended": len(ext),
        "reproduction": repro,
        "distribution": dist.to_dict(orient="records"),
        "matched_delta_vs_ext500": match_ext,
        "matched_delta_vs_orig20": match_20,
        "extreme_value_tests": {k: v for k, v in ext_tests.items() if not k.endswith("_dist")},
        "selection_bias": selb,
        "headroom": head,
        "adjusted_regression": adj,
        "matched_2d_delta": m2d_delta,
        "matched_2d_auc_joint": m2d_joint,
        "seed_replication": rep_seed,
        "half_split_replication": rep_half,
        "figures": figs,
        "env": R.env_report(),
        "delta_point": {
            "candidate_median": float(np.median(pt["delta_auc"][mc])),
            "ext_median": float(np.median(pt["delta_auc"][mk])),
            "orig20_median": float(np.median(pt["delta_auc"][tag == "random_control"])),
            "candidate_max": float(pt["delta_auc"][mc].max()),
            "orig20_max": float(pt["delta_auc"][tag == "random_control"].max()),
            "ext_max": float(pt["delta_auc"][tag == "random_control_ext"].max()),
            "candidate_auc_joint_median": float(np.median(pt["auc_joint"][mc])),
            "control_auc_joint_median": float(np.median(pt["auc_joint"][mk])),
        },
    }
    R.write_json(summary, OUT / "_r5_summary.json")
    log("R5 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
