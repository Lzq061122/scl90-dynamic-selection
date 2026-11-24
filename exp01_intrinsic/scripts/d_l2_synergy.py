"""EXP-01D 第 2 层：组合额外预测价值（ΔAUC）与信息论协同。

问题：在两题预算下，联合使用 (j,k) 是否比“只用其中更好的那一题”预测得更准？
本层**只**回答“组合是否带来额外 AUC”，不推断“先看一题后再换题的序贯收益”（第 3 层）。

受控采样规则（预先写定并落盘 d_pool_spec.json，见 build_pool）
--------------------------------------------------------------
- A 集：train 单题原始秩 AUC 前 20 名；
- B 集：train 两两互信息前 20 条边；
- 候选池 = A 集内全部两两（C(20,2)=190）∪ B 集（20），去重后约 210 对；
- 对照池：从未入选的边里随机抽 20 对（种子 20261124），用于给 ΔAUC 一个“无信息对照带”；
- 不做 4005 对全穷举（成本/多重比较），抽样规则与随机种子固定，可复跑。

口径
----
- AUC(j)：单题 one-hot(5) L2 逻辑回归在 train 内 5 折交叉拟合后的 val AUC；
- AUC(j,k)：两题 one-hot(10) 同族模型，同样 5 折交叉拟合，val 预测取 5 折模型平均；
- ΔAUC = AUC(j,k) - max(AUC(j), AUC(k))，>0 才叫“组合额外价值”；
- 敏感性：两题 25 格 one-hot（24 项，能捕捉交互）的 ΔAUC_inter；
- 信息论协同 = I((j,k);y) - I(j;y) - I(k;y)（train，nats），并给 500 次标签置换零分布。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

import d_common as C
from exp01 import config, data
from exp01 import stats as est

TOP_N_AUC = 20
TOP_N_MI = 20
N_RANDOM_CONTROL = 20
CONTROL_SEED = 20261124


def build_pool(seed: int) -> dict:
    """train-only 候选池（规则写进 d_pool_spec.json）。"""
    ds = data.get_dataset(seed)
    tr = ds.idx(split="train")
    X = ds.X[tr]
    y = ds.y[tr]
    auc_tr = np.array([est.auc_score(X[:, j], y) for j in range(C.N_ITEMS)])
    A = np.argsort(-auc_tr)[:TOP_N_AUC]
    Mtr = C.mi_matrix(X)
    iu = np.triu_indices(C.N_ITEMS, k=1)
    order = np.argsort(-Mtr[iu])[:TOP_N_MI]
    B = [(int(iu[0][p]), int(iu[1][p])) for p in order]
    inA = sorted(A.tolist())
    pool = set()
    for a in range(len(inA)):
        for b in range(a + 1, len(inA)):
            pool.add((int(inA[a]), int(inA[b])))
    for j, k in B:
        pool.add((j, k) if j < k else (k, j))
    pool = sorted(pool)

    all_pairs = [(int(iu[0][p]), int(iu[1][p])) for p in range(len(iu[0]))]
    rest = [p for p in all_pairs if p not in set(pool)]
    rng = np.random.default_rng(CONTROL_SEED)
    ctrl = [rest[i] for i in rng.choice(len(rest), size=N_RANDOM_CONTROL, replace=False)]

    return {
        "seed": int(seed),
        "rule": {
            "A_set": f"train 单题原始秩 AUC 前 {TOP_N_AUC} 名",
            "B_set": f"train 两两互信息前 {TOP_N_MI} 条边",
            "pool": "A 集内全部两两 ∪ B 集，去重",
            "random_control": f"未入选边中随机 {N_RANDOM_CONTROL} 对（numpy default_rng({CONTROL_SEED})）",
            "no_exhaustive": "不做 4005 对全穷举；单题价值与 MI 排序只在 train 上算",
        },
        "A_items": [f"S{int(j) + 1}" for j in inA],
        "B_edges": [f"S{j + 1}-S{k + 1}" for j, k in B],
        "pool_pairs": [f"S{j + 1}-S{k + 1}" for j, k in pool],
        "control_pairs": [f"S{j + 1}-S{k + 1}" for j, k in ctrl],
        "auc_train_top20": {f"S{int(j) + 1}": float(auc_tr[j])
                            for j in np.argsort(-auc_tr)[:TOP_N_AUC]},
    }


def mi_with_y(x_code: np.ndarray, y: np.ndarray) -> float:
    """I(X;Y)，x_code 为整数类别，Y 取 0/1。"""
    n = len(x_code)
    m = int(x_code.max()) + 1
    code = x_code.astype(np.int64) * 2 + y.astype(np.int64)
    P = np.bincount(code, minlength=m * 2).astype(float).reshape(m, 2) / n
    px = P.sum(axis=1, keepdims=True)
    py = P.sum(axis=0, keepdims=True)
    Q = px * py
    nz = P > 0
    return float(np.sum(P[nz] * np.log(P[nz] / Q[nz])))


def synergy_stats(X: np.ndarray, y: np.ndarray, pairs, rng: np.random.Generator) -> pd.DataFrame:
    """信息论协同及其置换零分布。

    协同 = I((j,k);y) - I(j;y) - I(k;y) = 交互信息 I(j;k;y)（三阶同号约定）：
    负值表示“冗余主导”（两题对 y 的信息大量重叠），正值表示“协同主导”。
    由于离散化 + 有限样本会给白送的正偏差，必须减去置换零分布均值再看。
    """
    iy = np.array([mi_with_y(X[:, j], y) for j in range(C.N_ITEMS)])
    pj = np.array([C.pair_code(X, j, k) for j, k in pairs], dtype=object)
    obs = np.array([mi_with_y(c, y) - iy[j] - iy[k] for (j, k), c in zip(pairs, pj)])
    null = np.empty((C.PERM_SYNERGY, len(pairs)))
    for b in range(C.PERM_SYNERGY):
        yp = rng.permutation(y)
        iyp = np.array([mi_with_y(X[:, j], yp) for j in range(C.N_ITEMS)])
        for t, ((j, k), c) in enumerate(zip(pairs, pj)):
            null[b, t] = mi_with_y(c, yp) - iyp[j] - iyp[k]
    return pd.DataFrame({
        "synergy": obs,
        "synergy_null_mean": null.mean(axis=0),
        "synergy_null_p95": np.percentile(null, 95, axis=0),
        "synergy_excess": obs - null.mean(axis=0),
        "synergy_perm_p": (null >= obs[None, :]).mean(axis=0),
    })


def _interaction_auc(Xtr, ytr, Xva, yva, j, k, seed, groups, mode) -> float:
    """25 格 one-hot（可捕捉交互）的两题交叉拟合 val AUC；分折口径与主模型一致。"""
    code = C.pair_code(Xtr, j, k)
    Ftr = np.zeros((len(code), C.N_CELLS), dtype=np.float32)
    Ftr[np.arange(len(code)), code] = 1.0
    code_va = C.pair_code(Xva, j, k)
    Fva = np.zeros((len(code_va), C.N_CELLS), dtype=np.float32)
    Fva[np.arange(len(code_va)), code_va] = 1.0
    splits, _ = C._split_folds(ytr, seed, C.FOLDS, groups, mode)
    acc = np.zeros(len(yva), dtype=np.float64)
    for a, _b in splits:
        model = C._make_lr(C.LR_C).fit(Ftr[a], ytr[a])
        acc += model.predict_proba(Fva)[:, 1]
    return est.auc_score(acc / len(splits), yva)


def main(seed0: int = C.MAIN_SEED) -> dict:
    spec = build_pool(seed0)
    C.write_json(spec, "d_pool_spec.json")
    C.log(f"候选池 {len(spec['pool_pairs'])} 对 + 对照 {len(spec['control_pairs'])} 对")
    pool = [(int(a[1:]) - 1, int(b[1:]) - 1) for a, b in
            (s.split("-") for s in spec["pool_pairs"])]
    ctrl = [(int(a[1:]) - 1, int(b[1:]) - 1) for a, b in
            (s.split("-") for s in spec["control_pairs"])]
    tag = {p: "candidate" for p in pool}
    for p in ctrl:
        tag[p] = "random_control"
    pairs = pool + ctrl

    ds0 = data.get_dataset(seed0)
    X = ds0.X
    A_list = [int(s[1:]) - 1 for s in spec["A_items"]]
    pair_pool_set = set(pool)
    Mtr_all = C.mi_matrix(X[ds0.idx(split="train")])
    Mfull = pd.read_csv(C.OUT_D / "d_pair_mi.csv", index_col=0).to_numpy()
    mi_by_group = pd.read_csv(C.OUT_D / "d_pair_mi_by_group.csv")

    # ---------------- 4 种子 × 2 种分折口径：交叉拟合 AUC ----------------
    # mode="group"：按 pattern_hash 分组（主口径，修正后）；mode="record"：记录级分折（旧口径，仅对照）
    per_seed: dict[int, dict] = {}
    for seed in config.SEEDS:
        ds = data.get_dataset(seed)
        tr, va = ds.idx(split="train"), ds.idx(split="val")
        Xtr, ytr, Xva, yva = ds.X[tr], ds.y[tr], ds.X[va], ds.y[va]
        gtr = ds.pattern_hash[tr]
        row = {"auc_single": {}, "delta": {}, "auc_joint": {}, "pred": {},
               "n_val": int(len(va)), "n_train_groups": int(len(np.unique(gtr))),
               "auc_single_train_raw": np.array(
                   [est.auc_score(Xtr[:, j], ytr) for j in range(C.N_ITEMS)])}
        for mode in C.MODES:
            singles = {j: C.crossfit_val(Xtr, ytr, Xva, [j], seed, groups=gtr, mode=mode)
                       for j in range(C.N_ITEMS)}
            auc_single = {j: est.auc_score(singles[j], yva) for j in range(C.N_ITEMS)}
            row["auc_single"][mode] = auc_single
            row["delta"][mode] = {}
            row["auc_joint"][mode] = {}
            if seed == seed0:
                row["single_pred_" + mode] = singles
            for j, k in pairs:
                pred = C.crossfit_val(Xtr, ytr, Xva, [j, k], seed, groups=gtr, mode=mode)
                row["auc_joint"][mode][(j, k)] = est.auc_score(pred, yva)
                row["delta"][mode][(j, k)] = (row["auc_joint"][mode][(j, k)]
                                              - max(auc_single[j], auc_single[k]))
                if seed == seed0:
                    row["pred"].setdefault(mode, {})[(j, k)] = pred
        per_seed[seed] = row
        C.log(f"seed={seed} 完成：2 口径 × (90 单题 + {len(pairs)} 对) 交叉拟合 "
              f"(val n={row['n_val']}, train 簇数 {row['n_train_groups']})")
        if seed == seed0:
            prim = row
            va0 = ds.idx(split="val")
            clusters0 = ds.pattern_hash[va0]
            yva0 = ds.y[va0]
            Xva0 = ds.X[va0]
            Xtr0, ytr0 = ds.X[ds.idx(split="train")], ds.y[ds.idx(split="train")]
            gtr0 = gtr

    # 主种子下重算两题预测（保存以做 bootstrap 与交互敏感性）
    cb = C.ClusterBoot(clusters0)
    boot_idx = cb.indices(C.BOOT_PAIR)
    C.log(f"val 聚类数 = {cb.n_clusters}；bootstrap {C.BOOT_PAIR} 次")

    rows = []
    for p in pairs:
        j, k = p
        rec = {
            "item_j": C.item_id(j), "item_k": C.item_id(k), "pool": tag[p],
            "factor_j": C.item_factor().get(j + 1, "additional"),
            "factor_k": C.item_factor().get(k + 1, "additional"),
            "n_val": int(len(yva0)),
        }
        for mode in C.MODES:
            pred_jk = prim["pred"][mode][p]
            aj = prim["auc_single"][mode][j]
            ak = prim["auc_single"][mode][k]
            auc_jk = est.auc_score(pred_jk, yva0)
            best_single_pred = (prim["single_pred_" + mode][j] if aj >= ak
                                else prim["single_pred_" + mode][k])

            def _f(idx, pj=pred_jk, bs=best_single_pred):
                return est.auc_score(pj[idx], yva0[idx]) - est.auc_score(bs[idx], yva0[idx])

            dist = cb.dist(_f, idxs=boot_idx)
            lo, hi = C.pct_ci(dist)
            auc_inter = _interaction_auc(Xtr0, ytr0, Xva0, yva0, j, k, seed0, gtr0, mode)
            deltas = [per_seed[s]["delta"][mode][p] for s in config.SEEDS]
            vals = {
                "auc_j": aj, "auc_k": ak, "auc_max_single": max(aj, ak),
                "auc_joint": auc_jk, "delta_auc": auc_jk - max(aj, ak),
                "delta_lo": lo, "delta_hi": hi,
                "delta_p_boot": C.boot_p_two_sided(dist),
                "delta_auc_inter": auc_inter - max(aj, ak),
                "delta_seed_min": float(np.min(deltas)),
                "delta_seed_max": float(np.max(deltas)),
                "delta_seed_mean": float(np.mean(deltas)),
                "delta_seeds_positive": int(np.sum(np.array(deltas) > 0)),
                "boot_reps": int(np.isfinite(dist).sum()),
            }
            for s_i, seed in enumerate(config.SEEDS):
                vals[f"delta_{seed}"] = per_seed[seed]["delta"][mode][p]
            if mode == "group":
                rec.update(vals)
            else:
                rec.update({f"{key}_recfold": v for key, v in vals.items()})
        rows.append(rec)
    df = pd.DataFrame(rows)

    # ---------------- 信息论协同 ----------------
    C.log("计算信息论协同与置换零分布")
    syn = synergy_stats(Xtr0, ytr0, pairs, np.random.default_rng(config.BOOTSTRAP_SEED))
    df = pd.concat([df, syn], axis=1)
    # MI（全局矩阵 + 群体内最大值）
    mg = {p: float(Mfull[p[0], p[1]]) for p in pairs}
    df["mi_global"] = [mg[p] for p in pairs]
    sub = mi_by_group
    gmax = {}
    for p in pairs:
        a, b = C.item_id(p[0]), C.item_id(p[1])
        m = sub[(sub["item_j"] == a) & (sub["item_k"] == b)]
        gmax[p] = float(m["mi_group"].max()) if len(m) else np.nan
    df["mi_group_max"] = [gmax[p] for p in pairs]
    # q 值：Lead 已修正 stats.bh_fdr（NaN 不参与校正，其余照常）→ 直接传原始 p，不再 fillna
    df["fdr_q_delta"] = est.bh_fdr(df["delta_p_boot"].to_numpy())
    df["fdr_q_synergy"] = est.bh_fdr(df["synergy_perm_p"].to_numpy())
    df = df.sort_values("delta_auc", ascending=False).reset_index(drop=True)
    df["rank_delta"] = np.arange(1, len(df) + 1)
    C.write_csv(df, "d_pair_synergy.csv")

    # ---------------- 伙伴扫描：同一下第一题下 89 个第二题的边际增益排序 ----------------
    # 目的：ΔAUC 恒为正（第二题几乎总会带来增量），因此“互补/冗余”必须看**同一第一题内**的排序。
    # 全部用 train 内 5 折 CV AUC（train-only，不碰 val），供第 3/4 层复用。
    C.log(f"伙伴扫描：{len(A_list)} 个第一题 × 89 个第二题（train 内 CV，两种分折口径）")
    tr0i = ds0.idx(split="train")
    Xtr_a, ytr_a = ds0.X[tr0i], ds0.y[tr0i]
    gtr_a = ds0.pattern_hash[tr0i]
    single_cv = {mode: {j: C.cv_auc_train(Xtr_a, ytr_a, [j], seed0, groups=gtr_a, mode=mode)
                        for j in range(C.N_ITEMS)} for mode in C.MODES}
    scan_rows = []
    for j in A_list:
        marg = {mode: {} for mode in C.MODES}
        block = []
        for k in range(C.N_ITEMS):
            if k == j:
                continue
            vals = {}
            for mode in C.MODES:
                pcv = C.cv_auc_train(Xtr_a, ytr_a, [j, k], seed0, groups=gtr_a, mode=mode)
                vals[mode] = pcv
                marg[mode][k] = pcv - single_cv[mode][j]
            block.append({
                "item_j": C.item_id(j), "item_k": C.item_id(k),
                "cv_auc_single_j": single_cv["group"][j], "cv_auc_pair": vals["group"],
                "marginal": marg["group"][k],
                "cv_auc_single_j_recfold": single_cv["record"][j],
                "cv_auc_pair_recfold": vals["record"],
                "marginal_recfold": marg["record"][k],
                "mi_train": float(Mtr_all[j, k]),
                "in_candidate_pool": 1 if (min(j, k), max(j, k)) in pair_pool_set else 0,
            })
        for mode, col, col_rec in (("group", "rank_within_j", None),
                                   ("record", None, "rank_within_j_recfold")):
            rk = {k: i + 1 for i, k in enumerate(sorted(marg[mode], key=lambda z: -marg[mode][z]))}
            for r in block:
                key = col or col_rec
                r[key] = rk[int(r["item_k"][1:]) - 1]
        scan_rows.extend(block)
        C.log(f"  第一题 S{j + 1} 完成（分组口径最佳伙伴 "
              f"S{min(marg['group'], key=lambda z: -marg['group'][z]) + 1}，"
              f"边际 {max(marg['group'].values()):+.4f}）")
    scan = pd.DataFrame(scan_rows)
    C.write_csv(scan, "d_pair_partner_scan.csv")

    # ---------------- 单题价值表 ----------------
    iv = pd.DataFrame({
        "item": [C.item_id(j) for j in range(C.N_ITEMS)],
        "factor": [C.item_factor().get(j + 1, "additional") for j in range(C.N_ITEMS)],
        "auc_train_raw": prim["auc_single_train_raw"],
        "auc_val_cf": [prim["auc_single"]["group"][j] for j in range(C.N_ITEMS)],
        "auc_val_cf_recfold": [prim["auc_single"]["record"][j] for j in range(C.N_ITEMS)],
        "auc_val_cf_by_seed_min": [min(per_seed[s]["auc_single"]["group"][j]
                                      for s in config.SEEDS) for j in range(C.N_ITEMS)],
        "auc_val_cf_by_seed_max": [max(per_seed[s]["auc_single"]["group"][j]
                                      for s in config.SEEDS) for j in range(C.N_ITEMS)],
    })
    iv["rank_train"] = iv["auc_train_raw"].rank(ascending=False).astype(int)
    iv["rank_val"] = iv["auc_val_cf"].rank(ascending=False).astype(int)
    iv = iv.sort_values("auc_train_raw", ascending=False).reset_index(drop=True)
    C.write_csv(iv, "d_item_value.csv")

    # ---------------- 图：ΔAUC top + 协同 ----------------
    _plot_synergy(df)

    # 伙伴扫描的关键数字：MI 与“同第一题内的边际增益排名”的关系
    scan_corr = float(sps.spearmanr(scan["mi_train"], scan["marginal"]).statistic)
    scan_corr_rank = float(sps.spearmanr(scan["mi_train"], -scan["rank_within_j"]).statistic)
    best_partner = (scan.sort_values(["item_j", "rank_within_j"])
                    .groupby("item_j").head(1)[["item_j", "item_k", "marginal", "mi_train"]]
                    .to_dict(orient="records"))
    high_mi_weak = (scan[scan["rank_within_j"] > 44]
                    .sort_values("mi_train", ascending=False).head(12)
                    [["item_j", "item_k", "mi_train", "marginal", "rank_within_j"]]
                    .to_dict(orient="records"))

    cand = df[df["pool"] == "candidate"]
    ctrl_df = df[df["pool"] == "random_control"]
    summary = {
        "n_candidate_pairs": int(len(cand)),
        "n_random_control": int(len(ctrl_df)),
        "delta_auc_max": float(cand["delta_auc"].max()),
        "delta_auc_max_pair": f"{cand.iloc[0]['item_j']}-{cand.iloc[0]['item_k']}",
        "delta_auc_median_candidate": float(cand["delta_auc"].median()),
        "delta_auc_median_random": float(ctrl_df["delta_auc"].median()),
        "n_delta_positive": int((cand["delta_auc"] > 0).sum()),
        "n_delta_ci_lo_gt0": int((cand["delta_lo"] > 0).sum()),
        "n_delta_seeds_all_positive": int((cand["delta_seeds_positive"] == 4).sum()),
        "n_delta_inter_positive": int((cand["delta_auc_inter"] > 0).sum()),
        "delta_inter_max": float(cand["delta_auc_inter"].max()),
        "synergy_max": float(cand["synergy"].max()),
        "synergy_min": float(cand["synergy"].min()),
        "n_synergy_excess_positive": int((cand["synergy_excess"] > 0).sum()),
        "n_synergy_perm_p_lt_0.05": int((cand["synergy_perm_p"] < 0.05).sum()),
        "top10_delta": cand.head(10)[
            ["item_j", "item_k", "delta_auc", "delta_lo", "delta_hi", "delta_auc_inter",
             "synergy", "synergy_excess", "synergy_perm_p", "delta_seeds_positive", "mi_global"]
        ].to_dict(orient="records"),
        "control_delta_summary": {
            "min": float(ctrl_df["delta_auc"].min()),
            "median": float(ctrl_df["delta_auc"].median()),
            "max": float(ctrl_df["delta_auc"].max()),
        },
        "partner_scan": {
            "n_rows": int(len(scan)),
            "n_first_items": len(A_list),
            "spearman_mi_vs_marginal": scan_corr,
            "spearman_mi_vs_marginal_rank": scan_corr_rank,
            "marginal_median": float(scan["marginal"].median()),
            "marginal_min": float(scan["marginal"].min()),
            "marginal_max": float(scan["marginal"].max()),
            "n_marginal_negative": int((scan["marginal"] < 0).sum()),
            "best_partner_by_first_item": best_partner,
            "high_mi_but_bottom_half_marginal": high_mi_weak,
        },
        "bh_fdr_note": "q 值用 Lead 修正后的 stats.bh_fdr（NaN 不参与校正）重算",
        "fold_mode_note": "主口径 mode=group（StratifiedGroupKFold 按 pattern_hash 分组）；"
                          "*_recfold 列 = 旧口径（记录级 StratifiedKFold），仅用于量化偏差",
        "mode_comparison": {
            "candidate_median_delta": {
                "group": float(cand["delta_auc"].median()),
                "record": float(cand["delta_auc_recfold"].median()),
                "diff": float(cand["delta_auc"].median() - cand["delta_auc_recfold"].median()),
            },
            "random_median_delta": {
                "group": float(ctrl_df["delta_auc"].median()),
                "record": float(ctrl_df["delta_auc_recfold"].median()),
                "diff": float(ctrl_df["delta_auc"].median()
                              - ctrl_df["delta_auc_recfold"].median()),
            },
            "candidate_max_delta": {
                "group": float(cand["delta_auc"].max()),
                "record": float(cand["delta_auc_recfold"].max()),
            },
            "n_ci_lo_gt0": {"group": int((cand["delta_lo"] > 0).sum()),
                            "record": int((cand["delta_lo_recfold"] > 0).sum())},
            "n_seeds_all_positive": {
                "group": int((cand["delta_seeds_positive"] == 4).sum()),
                "record": int((cand["delta_seeds_positive_recfold"] == 4).sum())},
            "marginal_median": {"group": float(scan["marginal"].median()),
                                "record": float(scan["marginal_recfold"].median())},
            "spearman_mi_vs_marginal": {
                "group": float(sps.spearmanr(scan["mi_train"], scan["marginal"]).statistic),
                "record": float(sps.spearmanr(scan["mi_train"],
                                              scan["marginal_recfold"]).statistic)},
            "candidate_beats_random_median": {
                "group": bool(cand["delta_auc"].median() > ctrl_df["delta_auc"].median()),
                "record": bool(cand["delta_auc_recfold"].median()
                               > ctrl_df["delta_auc_recfold"].median())},
        },
        "env": C.env_report(),
    }
    C.write_json(C.json_ready(summary), "d_synergy_summary.json")
    return summary


def _plot_synergy(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from exp01 import viz

    viz.setup_style()
    top = df[df["pool"] == "candidate"].head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    y = np.arange(len(top))
    ax = axes[0]
    ax.errorbar(top["delta_auc"], y,
                xerr=[top["delta_auc"] - top["delta_lo"], top["delta_hi"] - top["delta_auc"]],
                fmt="o", color="#2980b9", ecolor="#95a5a6", capsize=2)
    ax.axvline(0, color="#c0392b", lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a}-{b}" for a, b in zip(top["item_j"], top["item_k"])], fontsize=7)
    ax.set_xlabel("ΔAUC = AUC(j,k) − max(AUC(j), AUC(k))")
    ax.set_title("组合额外预测价值 top15（交叉拟合 val，按 pattern_hash 分组 5 折，"
                 "误差棒=聚类 bootstrap 95%CI）", fontsize=9)
    ax = axes[1]
    ax.barh(y, top["synergy"], color="#16a085", label="协同 I(j,k;y)−I(j;y)−I(k;y)")
    ax.plot(top["synergy_null_mean"], y, "o", color="#c0392b", ms=3,
            label="置换零分布均值（有限样本偏差）")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a}-{b}" for a, b in zip(top["item_j"], top["item_k"])], fontsize=7)
    ax.set_xlabel("nats")
    ax.set_title("信息论协同 vs 置换零分布")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    viz.save(fig, "d_synergy_top.png", sub="d")
    C.log("[FIG ] d_synergy_top.png")


if __name__ == "__main__":
    main()
