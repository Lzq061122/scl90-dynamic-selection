"""EXP-01D 第 1 层：统计关联（两两互信息、群体内 MI、群体内-全局差）。

本层只回答“两个题目的作答是否统计上关联”，**不**回答“联合起来是否预测更准”
（第 2 层）或“先看一题再换题是否有收益”（第 3 层）。三层不得互相替代。

产物
----
d_pair_mi.csv            90×90 全局互信息矩阵（nats，对角 0，全样本 n=14371）
d_pair_mi_train.csv      90×90 训练集互信息矩阵（仅 seed=20261021 的 train，供选池）
d_pair_mi_top_edges.csv  全局 MI 前 200 条边（长表）
d_pair_mi_by_group.csv   群体内 MI（仅 n>=300：G0/G3/G5/G6/G7，长表 j<k）
d_mi_diff.csv            群体内 MI - 全局 MI（点估计全量；聚类 bootstrap CI 只覆盖预声明的关注边集）
d_mi_summary.json        关键数字
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import d_common as C
from exp01 import config, data
from exp01 import stats as est

GROUPS = ("G0", "G3", "G5", "G6", "G7")   # n>=300（G2=84 被门槛排除）
TOP_EDGES = 200
FOCUS_TOP_GLOBAL = 40      # 预声明：全局 MI 最强 40 条边
FOCUS_TOP_AUC_POOL = 15    # 预声明：单题 train AUC 前 15 名的全部两两
FOCUS_TOP_DIFF_PER_G = 10  # 探索性：各群体 |diff| 前 10（按点估计选，需注意赢家诅咒）


def main() -> dict:
    ds = data.get_dataset(C.MAIN_SEED)
    X = ds.X
    n = len(ds)
    fac = C.item_factor()
    order, bounds, fnames = C.factor_order()

    # ---------------- 全局 MI（全样本） ----------------
    C.log("计算全局 90×90 互信息（全样本）")
    M = C.mi_matrix(X)

    mat = pd.DataFrame(M, index=[C.item_id(j) for j in range(C.N_ITEMS)],
                       columns=[C.item_id(j) for j in range(C.N_ITEMS)])
    mat.index.name = "item"
    C.write_csv(mat, "d_pair_mi.csv", index=True)

    # ---------------- 训练集 MI（选池用，不含 val） ----------------
    tr = ds.idx(split="train")
    Mtr = C.mi_matrix(X[tr])
    mat_tr = pd.DataFrame(Mtr, index=[C.item_id(j) for j in range(C.N_ITEMS)],
                          columns=[C.item_id(j) for j in range(C.N_ITEMS)])
    mat_tr.index.name = "item"
    C.write_csv(mat_tr, "d_pair_mi_train.csv", index=True)

    # ---------------- 全局 top 边（长表） ----------------
    iu = np.triu_indices(C.N_ITEMS, k=1)
    edges = pd.DataFrame({
        "item_j": iu[0], "item_k": iu[1],
        "mi_global": M[iu],
        "mi_train": Mtr[iu],
    })
    edges["item_j_id"] = [C.item_id(j) for j in edges["item_j"]]
    edges["item_k_id"] = [C.item_id(j) for j in edges["item_k"]]
    edges["factor_j"] = [fac.get(j + 1, "additional") for j in edges["item_j"]]
    edges["factor_k"] = [fac.get(j + 1, "additional") for j in edges["item_k"]]
    edges = edges.sort_values("mi_global", ascending=False).reset_index(drop=True)
    edges["rank_global"] = np.arange(1, len(edges) + 1)
    top_edges = edges.head(TOP_EDGES).copy()
    C.write_csv(top_edges[[
        "rank_global", "item_j_id", "item_k_id", "factor_j", "factor_k",
        "mi_global", "mi_train",
    ]], "d_pair_mi_top_edges.csv")

    # ---------------- 群体内 MI ----------------
    C.log("计算群体内 MI（G0/G3/G5/G6/G7）")
    rows = []
    group_masks: dict[str, np.ndarray] = {}
    group_M: dict[str, np.ndarray] = {}
    for g in GROUPS:
        mask = (ds.group_name == g)
        group_masks[g] = mask
        Mg = C.mi_matrix(X[mask])
        group_M[g] = Mg
        ng = int(mask.sum())
        rows.append(pd.DataFrame({
            "group": g, "n_group": ng,
            "item_j": [C.item_id(j) for j in iu[0]],
            "item_k": [C.item_id(j) for j in iu[1]],
            "mi_group": Mg[iu],
        }))
    by_group = pd.concat(rows, ignore_index=True)
    C.write_csv(by_group, "d_pair_mi_by_group.csv")

    # ---------------- 关注边集（预声明） ----------------
    auc_tr = np.array([est.auc_score(X[tr, j], ds.y[tr]) for j in range(C.N_ITEMS)])
    pool_items = set(np.argsort(-auc_tr)[:FOCUS_TOP_AUC_POOL].tolist())
    focus: dict[tuple[int, int], set[str]] = {}

    def _add(j, k, tag):
        a, b = (int(j), int(k)) if j < k else (int(k), int(j))
        focus.setdefault((a, b), set()).add(tag)

    for _, r in edges.head(FOCUS_TOP_GLOBAL).iterrows():
        _add(r["item_j"], r["item_k"], "top_global_mi")
    for j in pool_items:
        for k in pool_items:
            if j < k:
                _add(j, k, "top_auc_pool")
    diff_preview = {}
    for g in GROUPS:
        d = group_M[g][iu] - M[iu]
        diff_preview[g] = d
        for pos in np.argsort(-np.abs(d))[:FOCUS_TOP_DIFF_PER_G]:
            _add(iu[0][pos], iu[1][pos], f"top_abs_diff_{g}")
    C.log(f"关注边集大小 = {len(focus)}（点估计全量 {len(iu[0])} 条边不全部做 bootstrap）")

    # ---------------- 聚类 bootstrap：群体内 MI 与全局 MI 成对重抽样 ----------------
    C.log(f"聚类 bootstrap（{C.BOOT_PAIR} 次，按 pattern_hash）")
    cb = C.ClusterBoot(ds.pattern_hash)
    idxs = cb.indices(C.BOOT_PAIR)
    C.log(f"pattern_hash 簇数 = {cb.n_clusters}（唯一模式），重复簇占比 "
          f"{float((cb.sizes > 1).mean()):.3f}，最大簇 {int(cb.sizes.max())}")

    boot_rows = []
    focus_keys = sorted(focus)
    for t, (j, k) in enumerate(focus_keys):
        code = C.pair_code(X, j, k)
        dist_g = C.mi_pair_boot(code, idxs, mask=None)
        for g in GROUPS:
            mx = group_masks[g]
            dist_gm = C.mi_pair_boot(code, idxs, mask=mx)
            dist_diff = dist_gm - dist_g
            lo, hi = C.pct_ci(dist_diff)
            boot_rows.append({
                "group": g, "n_group": int(mx.sum()),
                "item_j": C.item_id(j), "item_k": C.item_id(k),
                "mi_global": float(M[j, k]), "mi_group": float(group_M[g][j, k]),
                "diff": float(group_M[g][j, k] - M[j, k]),
                "diff_lo": lo, "diff_hi": hi,
                "p_boot": C.boot_p_two_sided(dist_diff),
                "n_boot": int(np.isfinite(dist_diff).sum()),
                "selection": "+".join(sorted(focus[(j, k)])),
            })
        if (t + 1) % 40 == 0:
            C.log(f"  关注边 {t + 1}/{len(focus_keys)}")

    boot_df = pd.DataFrame(boot_rows)
    # 每群体内单独做 BH-FDR（Lead 已修正 stats.bh_fdr：NaN 不参与校正）
    boot_df["q_bh"] = np.nan
    for g, sub in boot_df.groupby("group"):
        boot_df.loc[sub.index, "q_bh"] = est.bh_fdr(sub["p_boot"].to_numpy())
    boot_key = {(r.group, r.item_j, r.item_k): r for r in boot_df.itertuples()}

    # ---------------- 全量 diff 表（点估计；CI 只给关注边集） ----------------
    C.log("拼装 d_mi_diff.csv（全量点估计 + 关注边集 CI）")
    diff_rows = []
    for g in GROUPS:
        ng = int(group_masks[g].sum())
        dvals = group_M[g][iu] - M[iu]
        for pos in range(len(iu[0])):
            j, k = int(iu[0][pos]), int(iu[1][pos])
            key = (g, C.item_id(j), C.item_id(k))
            rec = boot_key.get(key)
            diff_rows.append({
                "group": g, "n_group": ng,
                "item_j": C.item_id(j), "item_k": C.item_id(k),
                "mi_global": float(M[j, k]),
                "mi_group": float(group_M[g][j, k]),
                "diff": float(dvals[pos]),
                "diff_lo": (rec.diff_lo if rec is not None else np.nan),
                "diff_hi": (rec.diff_hi if rec is not None else np.nan),
                "p_boot": (rec.p_boot if rec is not None else np.nan),
                "q_bh": (rec.q_bh if rec is not None else np.nan),
                "booted": int(rec is not None),
                "selection": (rec.selection if rec is not None else ""),
            })
    diff_df = pd.DataFrame(diff_rows)
    diff_df["abs_diff"] = diff_df["diff"].abs()
    diff_df = diff_df.sort_values(["group", "abs_diff"], ascending=[True, False]).reset_index(drop=True)
    C.write_csv(diff_df, "d_mi_diff.csv")

    # ---------------- 关键数字 ----------------
    n_pairs = len(iu[0])
    imax = int(np.argmax(M[iu]))
    summary = {
        "n_records": n,
        "n_pairs": n_pairs,
        "pattern_clusters": cb.n_clusters,
        "mi_global_max": float(M[iu][imax]),
        "mi_global_max_pair": [C.item_id(int(iu[0][imax])), C.item_id(int(iu[1][imax]))],
        "mi_global_median": float(np.median(M[iu])),
        "mi_global_p95": float(np.percentile(M[iu], 95)),
        "n_pairs_mi_ge_0.15": int((M[iu] >= 0.15).sum()),
        "n_pairs_mi_ge_0.30": int((M[iu] >= 0.30).sum()),
        "group_n": {g: int(group_masks[g].sum()) for g in GROUPS},
        "group_median_mi": {g: float(np.median(group_M[g][iu])) for g in GROUPS},
        "group_max_mi": {g: float(group_M[g][iu].max()) for g in GROUPS},
        "focus_edges_bootstrapped": len(focus_keys),
        "boot_reps": C.BOOT_PAIR,
        "n_boot_ci_excludes_0": int(
            ((boot_df["diff_lo"] > 0) | (boot_df["diff_hi"] < 0)).sum()
        ),
        "n_boot_q_below_0.05": int((boot_df["q_bh"] < 0.05).sum()),
        "top_edge_table": top_edges.head(15)[
            ["item_j_id", "item_k_id", "factor_j", "factor_k", "mi_global"]
        ].to_dict(orient="records"),
        "per_group_top_diff_booted": (
            boot_df.assign(a=lambda d: d["diff"].abs())
            .sort_values("a", ascending=False)
            .groupby("group").head(5)[
                ["group", "item_j", "item_k", "mi_global", "mi_group", "diff", "diff_lo",
                 "diff_hi", "q_bh", "selection"]
            ].to_dict(orient="records")
        ),
        "env": C.env_report(),
    }
    C.write_json(C.json_ready(summary), "d_mi_summary.json")
    return summary


if __name__ == "__main__":
    main()
