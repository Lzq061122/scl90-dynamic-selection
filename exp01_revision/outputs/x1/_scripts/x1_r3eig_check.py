"""X1 独立复核 · R3 的 EIG 复核（循环性论证是否成立）+ 两套配方网格的互相对账。

1. 从 `r3_eig_recheck.csv` 的逐题列重算题级 Spearman / Top-5 Jaccard，核对 SUMMARY 值；
2. 检查"预计 ΔH vs 实际 ΔH"是否共享同一个模型（循环性），用列与代码两侧证据；
3. 检查 `r2_baseline_recipe_sensitivity.csv`（r-metrics 96 变体）与
   `r2_baseline_recipe_sensitivity.csv`/`r2_indep_recipe_grid.csv`（r-seq 96 变体）
   在主配方（n_bins=10, min_cell=20, per_repeat）上是否与 `r2_baselines.csv` 一致；
4. 统计各网格里"逐次 vs 单次"的 CI 跨零个数，核对 SUMMARY 表格。

运行：python exp01_revision/outputs/x1/_scripts/x1_r3eig_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]
REV = HERE.parents[3]
DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)
OUT = {}


def main():
    # ---------------- 1. EIG 复核 ----------------
    e = pd.read_csv(REV / "outputs" / "r3" / "r3_eig_recheck.csv")
    item = e[e["scope"] == "item"].copy()
    print("eig rows:", e.shape, "item rows:", item.shape)
    print("columns:", [c for c in e.columns])
    rows = []
    for k, g in item.groupby("budget"):
        r1 = sps.spearmanr(g["mean_exp_eig_raw"], g["realized_eig"]).statistic
        r2 = sps.spearmanr(g["mean_exp_eig_cal"], g["realized_eig"]).statistic
        r3 = sps.spearmanr(g["mean_exp_brier_raw"], g["realized_brier_true"]).statistic
        top5_pred = set(g.nlargest(5, "mean_exp_brier_raw")["item"])
        top5_true = set(g.nlargest(5, "realized_brier_true")["item"])
        rows.append(dict(budget=int(k), n=len(g),
                         spearman_eig_raw=r1, spearman_eig_cal=r2,
                         spearman_brier_vs_true=r3,
                         jaccard_top5_brier=len(top5_pred & top5_true) / len(top5_pred | top5_true),
                         ratio_exp_over_real=float(g["mean_exp_eig_raw"].mean()
                                                   / g["realized_eig"].mean())
                         if "realized_eig" in g else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(DETAIL / "x1_r3_eig_recomputed.csv", index=False, encoding="utf-8")
    OUT["eig_recomputed"] = df.to_dict("records")
    print(df.to_string(index=False))

    # 循环性证据：realized_eig 是怎么来的（列名 + 代码行）
    src = (REV / "scripts" / "r3_calibration.py").read_text(encoding="utf-8")
    OUT["circularity_evidence"] = dict(
        realized_uses_same_probe=("p_aft[:, i] = pa" in src and "probe.predict(H)" in src),
        realized_eig_from_model_entropy=("realized_eig = h_now.mean() - h_aft.mean(axis=0)" in src),
        realized_brier_true_uses_labels=("realized_brier_true_i = (((p_now[:, None] - yv[:, None]) ** 2).mean(axis=0)" in src),
        top5_brier_code=("top5_pred" in src or "jaccard" in src.lower()),
        note="realized_eig 用同一 probe 在真实作答后的熵下降；realized_brier_true_i 用真实标签 yv")

    # ---------------- 2. 两套配方网格对账 ----------------
    a = pd.read_csv(REV / "outputs" / "r2" / "r2_baseline_recipe_sensitivity.csv")
    b = pd.read_csv(REV / "outputs" / "r2_indep" / "r2_indep_recipe_grid.csv")
    base = pd.read_csv(REV / "outputs" / "r2" / "r2_baselines.csv")
    main = base[(base["baseline"] == "severity_totalK_bins") & (base["order"] == "random")]
    rep = {"a": dict(), "b": dict()}
    for name, g, col_pool, col_min in (("a", a, "repeats", "min_cell"),
                                       ("b", b, "n_repeats_used", "min_bin_n")):
        sel = g[(g["n_bins"] == 10) & (g[col_min] == 20) & (g[col_pool] > 1)]
        for _, r in sel.iterrows():
            m = main[main["budget"] == r["budget"]]
            if len(m):
                rep[name][int(r["budget"])] = dict(
                    grid_baseline=float(r["baseline_acc"]),
                    grid_diff=float(r[("paired_diff" if name == "a" else "diff_paired")]),
                    main_baseline=float(m.iloc[0]["acc_within_positive"]),
                    main_diff=float(m.iloc[0]["diff_model_minus_baseline"]))
    # 跨零统计
    cross = {}
    for name, g, col_pool in (("a", a, "repeats"), ("b", b, "n_repeats_used")):
        for pool_flag, lab in ((g[col_pool] > 1, "per_repeat"), (g[col_pool] == 1, "single")):
            sub = g[pool_flag]
            cross[f"{name}:{lab}"] = {
                str(int(k)): int(s["ci_crosses_0"].sum()) for k, s in sub.groupby("budget")}
    OUT["recipe_grid_main_recipe"] = rep
    OUT["recipe_grid_cross_zero"] = cross
    OUT["recipe_variants_positive_count"] = dict(
        a_positive=int((a["paired_diff"] > 0).sum()), a_n=int(len(a)),
        b_positive=int((b["diff_paired"] > 0).sum()), b_n=int(len(b)))
    OUT["pooling_columns_present"] = dict(a=("repeats" in a.columns),
                                          b=("n_repeats_used" in b.columns
                                             and "mode" in b.columns))

    (DETAIL / "x1_r3eig_summary.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(json.dumps({k: OUT[k] for k in ("circularity_evidence", "recipe_grid_main_recipe",
                                          "recipe_grid_cross_zero",
                                          "recipe_variants_positive_count",
                                          "pooling_columns_present")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
