"""X1 独立复核（第一批）· R5 部分：从 d_pair_synergy.csv 重算分布/匹配/极值检验。

只做**能从原产物直接重算**的量（扩展 480 对照由 r-audit 自己生成，本脚本不假设可得）：
1. 两组 ΔAUC 分布（中位/均值/分位/分位比），以及"100% 为正"是否属实；
2. 未匹配差值 = 均值之差（算术校验）；
3. 候选加权分桶匹配（桶=auc_max_single 五分位）+ 用候选桶占比加权的标准化差值，
   并检查**共同支撑**（哪些桶有候选、哪些桶只有对照）；
4. 从候选池抽 20 对的 max 分布（与"同 n 比较"的候选侧对账）；
5. 回归调整 ΔAUC ~ 1 + is_candidate + auc_max + auc_min 的系数与 OLS/HC1 CI；
6. 4 个重划分列的方向一致性、Cliff's δ、两个 max 的 bootstrap 区间是否重叠。

运行：python exp01_revision/outputs/x1/_scripts/x1_r5_verify.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
REPO = REV.parent
DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)

D = pd.read_csv(REPO / "exp01_intrinsic" / "outputs" / "d" / "d_pair_synergy.csv")
CAND = D[D["pool"] == "candidate"].reset_index(drop=True)
CTRL = D[D["pool"] == "random_control"].reset_index(drop=True)


def cliffs(x, y):
    """Cliff's delta：P(x>y) - P(x<y) 的样本估计。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    gt = sum((xi > y).sum() for xi in x)
    lt = sum((xi < y).sum() for xi in x)
    return (gt - lt) / (x.size * y.size)


def weighted_match(cand, ctrl, n_bins=5, edges=None):
    """候选加权分桶匹配：桶由 anc_max 决定，权重 = 候选在各桶的占比。"""
    if edges is None:
        q = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(np.concatenate([cand["auc_max_single"],
                                                      ctrl["auc_max_single"]]), q))
        edges[0], edges[-1] = -np.inf, np.inf
    cb = np.clip(np.searchsorted(edges, cand["auc_max_single"], side="right") - 1,
                 0, len(edges) - 2)
    tb = np.clip(np.searchsorted(edges, ctrl["auc_max_single"], side="right") - 1,
                 0, len(edges) - 2)
    rows, wsum, est = [], 0.0, 0.0
    for b in range(len(edges) - 1):
        mc = cb == b
        mt = tb == b
        nc, nt = int(mc.sum()), int(mt.sum())
        if nc == 0:
            rows.append(dict(bin=b, n_cand=nc, n_ctrl=nt, w=0.0, diff=np.nan))
            continue
        w = nc / len(cand)
        diff = float(cand.loc[mc, "delta_auc"].mean() - ctrl.loc[mt, "delta_auc"].mean()) \
            if nt > 0 else np.nan
        rows.append(dict(bin=b, n_cand=nc, n_ctrl=nt, w=w, diff=diff,
                         mean_cand=float(cand.loc[mc, "delta_auc"].mean()),
                         mean_ctrl=float(ctrl.loc[mt, "delta_auc"].mean()) if nt else np.nan))
        if nt > 0:
            wsum += w
            est += w * diff
    return pd.DataFrame(rows), est, wsum, edges


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    s2 = resid @ resid / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    # HC1
    meat = (X * resid[:, None] ** 2).T @ X
    cov_hc = np.linalg.inv(X.T @ X) @ meat @ np.linalg.inv(X.T @ X) * n / (n - k)
    se_hc = np.sqrt(np.diag(cov_hc))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, se_hc, r2


def main():
    out = {}
    a_c, a_t = CAND["delta_auc"].to_numpy(float), CTRL["delta_auc"].to_numpy(float)
    out["dist"] = dict(
        n_cand=int(a_c.size), n_ctrl=int(a_t.size),
        mean_cand=float(a_c.mean()), median_cand=float(np.median(a_c)),
        mean_ctrl=float(a_t.mean()), median_ctrl=float(np.median(a_t)),
        frac_pos_cand=float((a_c > 0).mean()), frac_pos_ctrl=float((a_t > 0).mean()),
        max_cand=float(a_c.max()), max_ctrl=float(a_t.max()),
        pair_max_cand=str(CAND.loc[CAND["delta_auc"].idxmax(), ["item_j", "item_k"]].tolist()),
        pair_max_ctrl=str(CTRL.loc[CTRL["delta_auc"].idxmax(), ["item_j", "item_k"]].tolist()),
        unmatched_diff=float(a_c.mean() - a_t.mean()),
        med_diff=float(np.median(a_c) - np.median(a_t)),
        cliffs_delta=float(cliffs(a_c, a_t)))

    # 分桶匹配（只用原 20 对照，可与 r5_matched_contrast.csv 的 vs_original20 逐行对账）
    tab, est, wsum, edges = weighted_match(CAND, CTRL)
    tab["edges"] = str(edges.tolist())
    tab.to_csv(DETAIL / "x1_r5_match_bins.csv", index=False, encoding="utf-8")
    out["match_orig20"] = dict(weighted_est=float(est), weight_sum=float(wsum),
                               n_usable_bins=int((tab["n_cand"] > 0).sum()),
                               n_bins_with_cand_and_ctrl=int(
                                   ((tab["n_cand"] > 0) & (tab["n_ctrl"] > 0)).sum()),
                               bins_zero_cand=int((tab["n_cand"] == 0).sum()),
                               bins_without_ctrl=int(((tab["n_cand"] > 0)
                                                      & (tab["n_ctrl"] == 0)).sum()))

    # 同 n 抽样：从候选池抽 20 对看 max
    rng = np.random.default_rng(20261124)
    sims = np.array([rng.choice(a_c, 20, replace=False).max() for _ in range(2000)])
    sims_ctrl = np.array([rng.choice(a_t, 20, replace=True).max() for _ in range(2000)])
    out["max_sampling"] = dict(
        cand_20_max_mean=float(sims.mean()),
        cand_20_max_ci=[float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))],
        ctrl_20_max_mean_bootreplace=float(sims_ctrl.mean()),
        ctrl_20_max_ci=[float(np.percentile(sims_ctrl, 2.5)),
                        float(np.percentile(sims_ctrl, 97.5))],
        p_ctrl_max_ge_obs_cand_max=float((sims_ctrl >= a_c.max()).mean()),
        p_ctrl20_gt_cand20=float((sims_ctrl > sims).mean()))

    # 回归调整（只用原 20 对照）；auc_min_single 由 min(auc_j, auc_k) 现算
    for _df in (CAND, CTRL):
        _df["auc_min_single"] = np.minimum(_df["auc_j"], _df["auc_k"])
    dd = pd.concat([CAND[["delta_auc", "auc_max_single", "auc_min_single"]],
                    CTRL[["delta_auc", "auc_max_single", "auc_min_single"]]],
                   ignore_index=True)
    is_c = np.r_[np.ones(len(CAND)), np.zeros(len(CTRL))]
    Xd = np.column_stack([np.ones(len(dd)), is_c,
                          dd["auc_max_single"].to_numpy(float),
                          dd["auc_min_single"].to_numpy(float)])
    beta, se, se_hc, r2 = ols(dd["delta_auc"].to_numpy(float), Xd)
    out["regression_orig20"] = dict(
        beta=beta.tolist(), se=se.tolist(), se_hc1=se_hc.tolist(), r2=float(r2),
        coef_ci95=[float(beta[1] - 1.96 * se[1]), float(beta[1] + 1.96 * se[1])],
        coef_ci95_hc1=[float(beta[1] - 1.96 * se_hc[1]), float(beta[1] + 1.96 * se_hc[1])],
        note="右尾只有 20 个对照点 → 该 CI 只描述「本样本内控制两题强度后的差异」，"
             "不是对总体候选池的推断")

    # 4 个重划分方向
    seed_rows = []
    for s in ("delta_20261021", "delta_20261022", "delta_20261023", "delta_20261024"):
        seed_rows.append(dict(seed=s, median_cand=float(CAND[s].median()),
                              median_ctrl=float(CTRL[s].median()),
                              mean_cand=float(CAND[s].mean()), mean_ctrl=float(CTRL[s].mean())))
    df_seed = pd.DataFrame(seed_rows)
    df_seed["cand_gt_ctrl_median"] = df_seed["median_cand"] > df_seed["median_ctrl"]
    df_seed.to_csv(DETAIL / "x1_r5_seed_direction.csv", index=False, encoding="utf-8")
    out["seed_direction"] = df_seed.to_dict("records")

    # 两个 max 的 bootstrap 区间（引自 r5_delta_distribution.csv，核对是否重叠且是否含对方 max）
    dist = pd.read_csv(REV / "outputs" / "r5" / "r5_delta_distribution.csv")
    g = dist[dist["variable"] == "delta_auc"].set_index("pool")
    cm, tm = g.loc["candidate(n=196)"], g.loc["random_control_original(n=20)"]
    out["max_bootstrap"] = dict(
        cand_max=float(cm["max"]), cand_boot=[float(cm["boot_max_lo"]), float(cm["boot_max_hi"])],
        ctrl_max=float(tm["max"]), ctrl_boot=[float(tm["boot_max_lo"]), float(tm["boot_max_hi"])],
        ctrl_max_inside_cand_ci=bool(cm["boot_max_lo"] <= tm["max"] <= cm["boot_max_hi"]),
        cand_max_inside_ctrl_ci=bool(tm["boot_max_lo"] <= cm["max"] <= tm["boot_max_hi"]),
        overlap=bool(max(cm["boot_max_lo"], tm["boot_max_lo"])
                     <= min(cm["boot_max_hi"], tm["boot_max_hi"])))

    # 四层分离与条件句：文本级只做"存在性"记录，不评价措辞
    summ = (REV / "outputs" / "r5" / "SUMMARY.md").read_text(encoding="utf-8")
    out["layer_separation_present"] = all(k in summ for k in
                                          ("L1 题目间统计关联", "L2 条件增量信息",
                                           "L3 信息论超可加", "L4 真实序贯决策收益"))
    out["conditional_phrasing_present"] = ("在本数据、本候选池" in summ)

    (DETAIL / "x1_r5_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("\n== 分桶 =="); print(tab.to_string(index=False))
    print("\n== 4 重划分方向 =="); print(df_seed.to_string(index=False))


if __name__ == "__main__":
    main()
