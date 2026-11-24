"""EXP-01D 第 4 层：冗余判据、冗余损失、代表案例与 MI 热力图。

预声明阈值（写进 deviations.md 说明为何需要两条规则）
--------------------------------------------------
- 规范字面规则 L：MI ≥ 0.15 且 Spearman(个体排序) ≥ 0.90。
  → 本数据上 **不可达**：任意两题的个体排序秩相关上限只有 0.641（0–4 计分 + 重度零膨胀
    导致跨题排序不可能高度一致）。字面规则的结果如实报告为 0 对。
- 操作化规则 O（预先声明、可复跑的相对阈值）：
  MI ≥ 0.15 且 ρ_resp ≥ 0.90 × ρ_max_obs（ρ_max_obs 为全样本两两 ρ_resp 的观测上限）。
  含义：“个体排序一致性达到本量表可观测上限的 90%”。
- 冗余损失：把簇内成员全放进面板 vs 只留代表题，交叉拟合 val AUC 之差（越小越冗余）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

import d_common as C
from exp01 import config, data
from exp01 import stats as est

MI_THR = 0.15
RHO_THR = 0.90
PANEL_TOP = 5
INCLUDE_THR = 0.10


def _rho_resp(X: np.ndarray) -> np.ndarray:
    R = np.column_stack([sps.rankdata(X[:, j]) for j in range(C.N_ITEMS)])
    return np.corrcoef(R, rowvar=False)


def _rho_profile(X: np.ndarray, groups) -> np.ndarray:
    """群体价值剖面一致性：每题 5 个群体均分 → 题对之间 Spearman（5 个点）。"""
    mu = np.column_stack([X[groups == g].mean(axis=0) for g in ("G0", "G3", "G5", "G6", "G7")])
    R = np.column_stack([sps.rankdata(mu[j]) for j in range(C.N_ITEMS)])
    return np.corrcoef(R, rowvar=False)


def _components(pairs: list[tuple[int, int]]) -> dict[int, int]:
    parent: dict[int, int] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    comp: dict[int, list[int]] = {}
    for node in list(parent):
        comp.setdefault(find(node), []).append(node)
    cid, out = {}, {}
    for i, (root, members) in enumerate(sorted(comp.items(), key=lambda kv: -len(kv[1]))):
        for m in members:
            cid[m] = i
        out[i] = sorted(members)
    return cid, out


def _panel_auc(Xtr, ytr, Xva, yva, cols, seed, groups, mode="group") -> float:
    pred = C.crossfit_val(Xtr, ytr, Xva, list(cols), seed, groups=groups, mode=mode)
    return est.auc_score(pred, yva)


def main(seed0: int = C.MAIN_SEED) -> dict:
    ds = data.get_dataset(seed0)
    X = ds.X
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    Xtr, ytr, Xva, yva = X[tr], ds.y[tr], X[va], ds.y[va]
    iu = np.triu_indices(C.N_ITEMS, k=1)

    M = pd.read_csv(C.OUT_D / "d_pair_mi.csv", index_col=0).to_numpy()
    rho = _rho_resp(X)
    rho_p = _rho_profile(X, ds.group_name)
    auc_tr = np.array([est.auc_score(Xtr[:, j], ytr) for j in range(C.N_ITEMS)])
    rank_tr = np.empty(C.N_ITEMS, dtype=int)
    rank_tr[np.argsort(-auc_tr)] = np.arange(1, C.N_ITEMS + 1)

    mi_v, rho_v, rho_p_v = M[iu], rho[iu], rho_p[iu]
    rho_max = float(rho_v.max())
    rho_oper = RHO_THR * rho_max
    C.log(f"ρ_resp 观测上限 = {rho_max:.4f} → 操作化阈值 {rho_oper:.4f}")

    # 伙伴扫描（同第一题内的边际增益排名）
    scan = pd.read_csv(C.OUT_D / "d_pair_partner_scan.csv")
    scan_idx = {(r.item_j, r.item_k): r for r in scan.itertuples()}

    # ---------------- 两套规则 ----------------
    literal_mask = (mi_v >= MI_THR) & (rho_v >= RHO_THR)
    oper_mask = (mi_v >= MI_THR) & (rho_v >= rho_oper)
    mi_only = mi_v >= MI_THR
    C.log(f"字面规则命中 {int(literal_mask.sum())} 对；操作化规则命中 {int(oper_mask.sum())} 对；"
          f"仅 MI≥{MI_THR} 命中 {int(mi_only.sum())} 对")

    def pairs_of(mask):
        return [(int(iu[0][k]), int(iu[1][k])) for k in np.where(mask)[0]]

    cid_oper, comp_oper = _components(pairs_of(oper_mask)) if oper_mask.any() else ({}, {})
    cid_mi, comp_mi = _components(pairs_of(mi_only))

    # ---------------- 冗余损失（面板法） ----------------
    gtr = ds.pattern_hash[tr]
    top_panel = list(np.argsort(-auc_tr)[:PANEL_TOP])
    auc_panel_full = _panel_auc(Xtr, ytr, Xva, yva, top_panel, seed0, gtr)
    auc_panel_full_rec = _panel_auc(Xtr, ytr, Xva, yva, top_panel, seed0, gtr, mode="record")
    C.log(f"参考面板 top{PANEL_TOP} = {[C.item_id(j) for j in top_panel]}，"
          f"val AUC 分组口径 = {auc_panel_full:.4f}（记录级 {auc_panel_full_rec:.4f}）")

    cluster_rows = []
    for rule, comps in (("operational", comp_oper), ("mi_only", comp_mi)):
        for ci, members in comps.items():
            if len(members) < 2:
                continue
            rep = int(max(members, key=lambda j: auc_tr[j]))
            rest = [j for j in top_panel if j not in members]
            base = [rep] + rest
            auc_rep = _panel_auc(Xtr, ytr, Xva, yva, base, seed0, gtr)
            auc_rep_rec = _panel_auc(Xtr, ytr, Xva, yva, base, seed0, gtr, mode="record")
            if len(members) <= 6:
                auc_all = _panel_auc(Xtr, ytr, Xva, yva, sorted(members) + rest, seed0, gtr)
                auc_all_rec = _panel_auc(Xtr, ytr, Xva, yva, sorted(members) + rest, seed0,
                                         gtr, mode="record")
            else:
                auc_all = auc_all_rec = np.nan
            pair_mi = [M[a, b] for a in members for b in members if a < b]
            pair_rho = [rho[a, b] for a in members for b in members if a < b]
            cluster_rows.append({
                "rule": rule, "cluster_id": ci, "cluster_size": len(members),
                "members": ";".join(C.item_id(j) for j in members),
                "rep_item": C.item_id(rep), "rep_auc_train": float(auc_tr[rep]),
                "mean_mi": float(np.mean(pair_mi)), "max_mi": float(np.max(pair_mi)),
                "mean_rho_resp": float(np.mean(pair_rho)),
                "panel_auc_rep_only": auc_rep,
                "panel_auc_all_members": auc_all,
                "redundancy_loss": (auc_all - auc_rep) if np.isfinite(auc_all) else np.nan,
                "panel_auc_rep_only_recfold": auc_rep_rec,
                "panel_auc_all_members_recfold": auc_all_rec,
                "redundancy_loss_recfold": ((auc_all_rec - auc_rep_rec)
                                            if np.isfinite(auc_all_rec) else np.nan),
                "members_rank_train": ";".join(str(int(rank_tr[j])) for j in members),
            })
    clusters = pd.DataFrame(cluster_rows)
    C.write_csv(clusters, "d_redundancy_clusters.csv")

    cluster_of = {C.item_id(j): int(cid_oper.get(j, -1)) for j in range(C.N_ITEMS)}

    # ---------------- 对级冗余表 ----------------
    keep = np.where(mi_v >= INCLUDE_THR)[0]
    rows = []
    for k in keep:
        j, kk = int(iu[0][k]), int(iu[1][k])
        a, b = C.item_id(j), C.item_id(kk)
        rec = scan_idx.get((a, b))
        rows.append({
            "item_j": a, "item_k": b,
            "factor_j": C.item_factor().get(j + 1, "additional"),
            "factor_k": C.item_factor().get(kk + 1, "additional"),
            "mi_global": float(M[j, kk]),
            "rho_resp": float(rho[j, kk]),
            "rho_profile": float(rho_p[j, kk]),
            "rho_resp_rel": float(rho[j, kk] / rho_max),
            "marginal_given_j": (float(rec.marginal) if rec is not None else np.nan),
            "rank_within_j": (int(rec.rank_within_j) if rec is not None else np.nan),
            "redundant_literal": int(literal_mask[k]),
            "redundant_operational": int(oper_mask[k]),
            "cluster_id_operational": int(cid_oper.get(j, -1)) if int(oper_mask[k]) else -1,
            "rep_item": (C.item_id(int(max(comp_oper[cid_oper[j]], key=lambda z: auc_tr[z])))
                         if int(oper_mask[k]) else ""),
            "rank_train_j": int(rank_tr[j]), "rank_train_k": int(rank_tr[kk]),
        })
    red = pd.DataFrame(rows).sort_values("mi_global", ascending=False).reset_index(drop=True)
    C.write_csv(red, "d_redundancy.csv")

    # ---------------- 代表案例 ----------------
    cases = _representative_cases(red, clusters, scan_idx, M, rho, auc_tr, rank_tr, iu)
    C.write_csv(cases, "d_representative_cases.csv")

    # ---------------- 图：MI 热力图 ----------------
    _plot_heatmap(M)

    summary = {
        "rho_resp_max": rho_max,
        "rho_operational_threshold": rho_oper,
        "n_pairs_mi_ge_0.15": int(mi_only.sum()),
        "n_pairs_literal_rule": int(literal_mask.sum()),
        "n_pairs_operational_rule": int(oper_mask.sum()),
        "n_clusters_operational": int(len([c for c in comp_oper.values() if len(c) > 1])),
        "n_clusters_mi_only": int(len([c for c in comp_mi.values() if len(c) > 1])),
        "n_singletons_mi_only": int(len([c for c in comp_mi.values() if len(c) == 1])),
        "panel_full_auc": float(auc_panel_full),
        "panel_full_auc_recfold": float(auc_panel_full_rec),
        "fold_mode_note": "冗余损失主口径 = 按 pattern_hash 分组 5 折；*_recfold = 旧记录级分折",
        "clusters": clusters.to_dict(orient="records"),
        "rho_max_pair": [C.item_id(int(iu[0][np.argmax(rho_v)])),
                         C.item_id(int(iu[1][np.argmax(rho_v)]))],
        "cases": cases[["case_type", "item_j", "item_k", "stability"]].to_dict(orient="records"),
        "env": C.env_report(),
    }
    C.write_json(C.json_ready(summary), "d_redundancy_summary.json")
    return summary


def _representative_cases(red, clusters, scan_idx, M, rho, auc_tr, rank_tr, iu) -> pd.DataFrame:
    """5 个代表案例：冗余 / 增量最大 / 高 MI 低增量 / 价值一般但改变排序 / 序贯不增益。"""
    syn = pd.read_csv(C.OUT_D / "d_pair_synergy.csv")
    seq = pd.read_csv(C.OUT_D / "d_sequential_gain.csv")
    vc = pd.read_csv(C.OUT_D / "d_value_changers.csv")

    def from_syn(row, ctype, note):
        return {
            "case_type": ctype, "item_j": row["item_j"], "item_k": row["item_k"],
            "mi_global": float(row["mi_global"]), "rho_resp": float(
                rho[int(row["item_j"][1:]) - 1, int(row["item_k"][1:]) - 1]),
            "auc_j": float(row["auc_j"]), "auc_k": float(row["auc_k"]),
            "delta_auc": float(row["delta_auc"]), "delta_lo": float(row["delta_lo"]),
            "delta_hi": float(row["delta_hi"]),
            "delta_seeds_positive": int(row["delta_seeds_positive"]),
            "synergy": float(row["synergy"]),
            "synergy_excess": float(row["synergy_excess"]),
            "synergy_perm_p": float(row["synergy_perm_p"]),
            "marginal_given_j": float(row["marginal_given_j"]) if pd.notna(
                row.get("marginal_given_j", np.nan)) else np.nan,
            "rank_within_j": float(row["rank_within_j"]) if pd.notna(
                row.get("rank_within_j", np.nan)) else np.nan,
            "seeds_in_top10": np.nan, "redundancy_loss": np.nan,
            "stability": "稳定" if int(row["delta_seeds_positive"]) == 4 else "不稳定",
            "note": note,
        }

    out = []
    # 1) 冗余代表：MI 最高的那一对
    top_mi = syn.sort_values("mi_global", ascending=False).iloc[0]
    out.append(from_syn(top_mi, "冗余（MI 最高）",
                        "本数据 MI 最高的题对；字面冗余规则不可达，只能按 MI+相对排序一致性判断"))
    # 2) 组合增量最大
    best = syn[syn["pool"] == "candidate"].sort_values("delta_auc", ascending=False).iloc[0]
    out.append(from_syn(best, "组合增量最大",
                        "ΔAUC 最大，但信息论协同为负：两题互补来自“两项相加更像严重度”，不是超加性"))
    # 3) 高 MI 但增量最小（次可加且增量小）
    hi = syn[(syn["mi_global"] >= 0.15) & (syn["pool"] == "candidate")]
    hi = hi if len(hi) else syn[syn["pool"] == "candidate"]
    worst = hi.sort_values("delta_auc").iloc[0]
    out.append(from_syn(worst, "高 MI 低增量（次可加+低增量）",
                        "MI 高但联合增量最小：典型“信息重叠替代不了额外信息”的情况"))
    # 4) 价值一般却改变排序
    ch = vc[vc["is_value_changer"] == 1].head(1)
    if len(ch):
        r = ch.iloc[0]
        item = r["item_k"]
        det = pd.read_csv(C.OUT_D / "d_conditional_rank_shift.csv")
        d1 = det[(det["split"] == "train") & (det["item_k"] == item) & (det["sub_rank"] <= 10)]
        cond = d1.sort_values("sub_auc", ascending=False).iloc[0] if len(d1) else None
        j = cond["item_j"] if cond is not None else ""
        rec = scan_idx.get((j, item))
        out.append({
            "case_type": "价值一般但改变排序", "item_j": j, "item_k": item,
            "mi_global": float(M[int(j[1:]) - 1, int(item[1:]) - 1]) if j else np.nan,
            "rho_resp": float(rho[int(j[1:]) - 1, int(item[1:]) - 1]) if j else np.nan,
            "auc_j": np.nan, "auc_k": np.nan, "delta_auc": np.nan, "delta_lo": np.nan,
            "delta_hi": np.nan, "delta_seeds_positive": int(r["seeds_in_top10"]),
            "synergy": np.nan, "synergy_excess": np.nan, "synergy_perm_p": np.nan,
            "marginal_given_j": float(rec.marginal) if rec is not None else np.nan,
            "rank_within_j": float(rec.rank_within_j) if rec is not None else np.nan,
            "seeds_in_top10": int(r["seeds_in_top10"]),
            "redundancy_loss": np.nan,
            "stability": "稳定（4/4 种子）" if int(r["seeds_in_top10"]) == 4 else "部分复现",
            "note": (f"全局 train AUC 排名 {int(r['global_rank'])}，但在 {int(r['n_cond_top10'])} "
                     f"个 (第一题,取值) 条件下进入前 10；最佳条件 {j}={int(cond['value'])} 时 "
                     f"子组 AUC={float(cond['sub_auc']):.3f}（n={int(cond['n_sub'])}）"
                     if cond is not None else ""),
        })
    # 5) 序贯：固定 vs 动态
    r = seq.iloc[0]
    out.append({
        "case_type": "序贯不增益（层 3 代表）", "item_j": r["j1"], "item_k": r["k_fixed"],
        "mi_global": np.nan, "rho_resp": np.nan, "auc_j": np.nan, "auc_k": np.nan,
        "delta_auc": float(r["net_gain"]), "delta_lo": float(r["gain_lo"]),
        "delta_hi": float(r["gain_hi"]), "delta_seeds_positive": int((seq["net_gain"] > 0).sum()),
        "synergy": np.nan, "synergy_excess": np.nan, "synergy_perm_p": np.nan,
        "marginal_given_j": np.nan, "rank_within_j": np.nan, "seeds_in_top10": np.nan,
        "redundancy_loss": np.nan,
        "stability": "稳定（4/4 种子为负）" if int((seq["net_gain"] > 0).sum()) == 0 else "不稳定",
        "note": (f"固定第二题 S{r['k_fixed'][1:]}，按答案换题后 val AUC 变化 {r['net_gain']:+.4f}"
                 f"（CI [{r['gain_lo']:+.4f}, {r['gain_hi']:+.4f}]）；候选池内事后选择上界仅 "
                 f"{r['oracle_gain']:+.4f}"),
    })
    df = pd.DataFrame(out)
    df.insert(0, "case_id", np.arange(1, len(df) + 1))
    cols = ["case_id", "case_type", "item_j", "item_k", "mi_global", "rho_resp",
            "auc_j", "auc_k", "delta_auc", "delta_lo", "delta_hi", "delta_seeds_positive",
            "synergy", "synergy_excess", "synergy_perm_p", "marginal_given_j",
            "rank_within_j", "seeds_in_top10", "redundancy_loss", "stability", "note"]
    return df[cols]


def _plot_heatmap(M: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    from exp01 import viz

    viz.setup_style()
    order, bounds, names = C.factor_order()
    Mo = M[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(9.6, 8.2))
    im = ax.imshow(Mo, cmap="magma", vmin=0, vmax=float(np.percentile(M[np.triu_indices(90, 1)], 99.5)))
    ax.set_xticks(range(C.N_ITEMS))
    ax.set_xticklabels([C.item_id(j) for j in order], rotation=90, fontsize=4.6)
    ax.set_yticks(range(C.N_ITEMS))
    ax.set_yticklabels([C.item_id(j) for j in order], fontsize=4.6)
    for b in bounds[1:]:
        ax.axhline(b - 0.5, color="#7f8c8d", lw=0.5, alpha=0.7)
        ax.axvline(b - 0.5, color="#7f8c8d", lw=0.5, alpha=0.7)
    centres = [(bounds[i] + (bounds[i + 1] if i + 1 < len(bounds) else C.N_ITEMS)) / 2
               for i in range(len(names))]
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(centres)
    ax2.set_xticklabels(names, fontsize=6.5, rotation=30, ha="left")
    ax2.tick_params(length=0)
    ax.set_title("SCL-90 两两互信息（nats，全样本 n=14371，按因子分块，对角置 0）", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.grid(False)
    fig.tight_layout()
    viz.save(fig, "d_mi_heatmap.png", sub="d")
    C.log("[FIG ] d_mi_heatmap.png")


if __name__ == "__main__":
    main()
