"""EXP-01D 第 3 层：序贯决策收益（知道第一题作答后再选第二题 vs 固定第二题）。

**本层只检验一个很窄的设定**（EXP-01-R4 已逐处限定，任何引用必须带上这些条件）：
- 预算固定 **2 题**；
- 第一题固定为 **S46**（主种子 train 单题 AUC 最高）；
- 第二题只能在**有限候选池**内选：top-20 AUC ∪ 第一题的 top-10 MI 伙伴（Kset）；
- 优化目标是**总体阳性 AUC**（不是子群召回/模式识别）。

比较三种策略：
- 固定题序：第一题 j1 固定，第二题 k_fixed 也固定
  （在 Kset 内按 train 内 5 折 CV AUC 选最优）；
- 按答案换题：观察到 j1 的具体取值 v 后，用 train 子组判别力挑第二题 k*(v)；
- 两条参照线：**候选池内事后选择**（用 val 自己挑该选哪题，只作**候选池内事后选择上界**，
  不是通用/理论界）与随机换题（500 次随机分配）。

净增益 = AUC(按答案换题) - AUC(固定题序)，成对聚类 bootstrap 95%CI，4 个划分种子各自复现。
结论只能读作：「在 2 题预算、固定第一题 S46、候选池 top-20 AUC ∪ top-10 MI 伙伴、目标总体 AUC
的设定下，按第一题答案换第二题相对固定第二题无净增益」；3 题及以上预算、换第一题、更宽候选池
**本轮均未检验**。
另出 `d_conditional_rank_shift.csv`：条件在 (j, v) 下 90 题的子组 AUC 与全局排名对比，
用于回答“哪些单题价值一般却能改变后续题目的价值排序”。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import d_common as C
from exp01 import config, data
from exp01 import stats as est

TOP_N_AUC = 20
TOP_N_AUC_FIRST = 10          # 条件排名分析的第一题池（train AUC 前 10）
TOP_N_MI_PARTNER = 10         # Kset 额外并入 j1 的 MI 前 10 伙伴
CONTROL_SEED = 20261124


def _sub_auc(X: np.ndarray, y: np.ndarray, j: int, v: int) -> tuple[np.ndarray, int]:
    m = X[:, j] == v
    n = int(m.sum())
    if n < C.MIN_SUBGROUP_N:
        return np.full(C.N_ITEMS, np.nan), n
    yy = y[m]
    out = np.array([est.auc_score(X[m, k], yy) for k in range(C.N_ITEMS)])
    return out, n


def conditional_shift(X: np.ndarray, y: np.ndarray, first_items, global_auc) -> pd.DataFrame:
    """条件在 (j, v) 下每题的子组 AUC 与排名变化。"""
    order = np.argsort(-global_auc)
    rank_global = np.empty(C.N_ITEMS, dtype=int)
    rank_global[order] = np.arange(1, C.N_ITEMS + 1)
    rows = []
    for j in first_items:
        for v in range(C.N_VALUES):
            sub, n = _sub_auc(X, y, j, v)
            if n < C.MIN_SUBGROUP_N:
                rows.append({"item_j": C.item_id(j), "value": v, "n_sub": n, "skipped": 1})
                continue
            ok = np.isfinite(sub)
            rank_sub = np.empty(C.N_ITEMS, dtype=int)
            rank_sub[:] = 10 ** 6
            ordv = np.argsort(-sub[ok])
            rank_sub[np.where(ok)[0][ordv]] = np.arange(1, ok.sum() + 1)
            for k in range(C.N_ITEMS):
                rows.append({
                    "item_j": C.item_id(j), "value": v, "n_sub": n, "skipped": 0,
                    "item_k": C.item_id(k), "sub_auc": float(sub[k]),
                    "global_auc": float(global_auc[k]),
                    "global_rank": int(rank_global[k]),
                    "sub_rank": int(rank_sub[k]),
                    "rank_shift": int(rank_global[k] - rank_sub[k]),
                })
    return pd.DataFrame(rows)


def main(seed0: int = C.MAIN_SEED) -> dict:
    ds0 = data.get_dataset(seed0)
    X = ds0.X
    # 第一题与 Kset 由主种子 train 决定，之后 4 个种子沿用（隔离“划分”变化）
    tr0 = ds0.idx(split="train")
    auc_tr = np.array([est.auc_score(X[tr0, j], ds0.y[tr0]) for j in range(C.N_ITEMS)])
    j1 = int(np.argmax(auc_tr))
    Mtr = C.mi_matrix(X[tr0])
    A = np.argsort(-auc_tr)[:TOP_N_AUC].tolist()
    partners_mi = [int(k) for k in np.argsort(-Mtr[j1])[:TOP_N_MI_PARTNER]]
    kset = sorted({int(k) for k in A + partners_mi if int(k) != j1})
    C.log(f"第一题 j1=S{j1 + 1}（train AUC={auc_tr[j1]:.4f}）；Kset={len(kset)} 题")

    rows, per_seed_rows, picks = [], [], {}
    for seed in config.SEEDS:
        ds = data.get_dataset(seed)
        tr, va = ds.idx(split="train"), ds.idx(split="val")
        Xtr, ytr, Xva, yva = ds.X[tr], ds.y[tr], ds.X[va], ds.y[va]
        gtr = ds.pattern_hash[tr]

        # 子组判别力（与分折口径无关）：train 上 (j1=v) 子组里各候选题的 |AUC-0.5|
        sub_strength = {}
        for v in range(C.N_VALUES):
            m = Xtr[:, j1] == v
            if int(m.sum()) < C.MIN_SUBGROUP_N:
                sub_strength[v] = None
                continue
            sub_strength[v] = np.array([abs(est.auc_score(Xtr[m, k], ytr[m]) - 0.5)
                                        for k in kset])
        # 候选池内事后选择（用 val 自己挑该选哪题；只能读作候选池内事后选择上界）
        val_sub = {}
        for v in range(C.N_VALUES):
            m = Xva[:, j1] == v
            if int(m.sum()) < 50:
                val_sub[v] = None
                continue
            val_sub[v] = np.array([est.auc_score(Xva[m, k], yva[m]) for k in kset])
        vvals = Xva[:, j1]
        cb = C.ClusterBoot(ds.pattern_hash[va])
        cb.rng = np.random.default_rng(config.BOOTSTRAP_SEED)
        boot_idx = cb.indices(C.BOOT_HEADLINE)   # 两种口径共用同一批重抽样 → 成对可比

        rec = {"seed": seed, "j1": C.item_id(j1), "n_val": int(len(yva)),
               "n_train_groups": int(len(np.unique(gtr)))}
        for mode in C.MODES:
            pair_pred, pair_cv = {}, {}
            for k in kset:
                pair_pred[k] = C.crossfit_val(Xtr, ytr, Xva, [j1, k], seed,
                                              groups=gtr, mode=mode)
                pair_cv[k] = C.cv_auc_train(Xtr, ytr, [j1, k], seed, groups=gtr, mode=mode)
            k_fixed = max(kset, key=lambda k: pair_cv[k])
            k_dyn = {v: (k_fixed if sub_strength[v] is None
                         else int(np.array(kset)[int(np.argmax(sub_strength[v]))]))
                     for v in range(C.N_VALUES)}
            k_oracle = {v: (k_fixed if val_sub[v] is None
                            else int(np.array(kset)[int(np.argmax(val_sub[v]))]))
                        for v in range(C.N_VALUES)}
            auc_choices = {k: est.auc_score(pair_pred[k], yva) for k in kset}
            score_fixed = pair_pred[k_fixed]
            score_dyn = np.empty(len(yva))
            score_oracle = np.empty(len(yva))
            for v in range(C.N_VALUES):
                m = vvals == v
                score_dyn[m] = pair_pred[k_dyn[v]][m]
                score_oracle[m] = pair_pred[k_oracle[v]][m]
            auc_fixed = est.auc_score(score_fixed, yva)
            auc_dyn = est.auc_score(score_dyn, yva)
            auc_oracle = est.auc_score(score_oracle, yva)

            rng = np.random.default_rng(CONTROL_SEED)
            rand_aucs = []
            for _ in range(500):
                kk = {v: int(rng.choice(kset)) for v in range(C.N_VALUES)}
                sc = np.empty(len(yva))
                for v in range(C.N_VALUES):
                    sc[vvals == v] = pair_pred[kk[v]][vvals == v]
                rand_aucs.append(est.auc_score(sc, yva))
            rand_aucs = np.asarray(rand_aucs)

            dist = cb.dist(lambda idx: est.auc_score(score_dyn[idx], yva[idx])
                           - est.auc_score(score_fixed[idx], yva[idx]), idxs=boot_idx)
            vals = {
                "k_fixed": C.item_id(k_fixed),
                "auc_fixed": auc_fixed, "auc_dynamic": auc_dyn, "auc_oracle": auc_oracle,
                "net_gain": auc_dyn - auc_fixed,
                "gain_lo": C.pct_ci(dist)[0], "gain_hi": C.pct_ci(dist)[1],
                "gain_p": C.boot_p_two_sided(dist),
                "oracle_gain": auc_oracle - auc_fixed,
                "random_mean_gain": float(rand_aucs.mean() - auc_fixed),
                "random_p95_gain": float(np.percentile(rand_aucs, 95) - auc_fixed),
                "n_random_ge_dynamic": int((rand_aucs >= auc_dyn).sum()),
                "k_dyn_by_value": ";".join(f"v{v}->S{k_dyn[v] + 1}" for v in range(C.N_VALUES)),
                "k_oracle_by_value": ";".join(f"v{v}->S{k_oracle[v] + 1}"
                                              for v in range(C.N_VALUES)),
                "n_boot": int(np.isfinite(dist).sum()),
                "switched_values": int(sum(1 for v in range(C.N_VALUES)
                                           if k_dyn[v] != k_fixed)),
                "best_fixed_choice_auc_val": max(auc_choices.values()),
                "best_fixed_choice_item": C.item_id(max(auc_choices, key=auc_choices.get)),
            }
            if mode == "group":
                rec.update(vals)
            else:
                rec.update({f"{key}_recfold": v for key, v in vals.items()})
            if seed == seed0 and mode == "group":
                picks = {"j1": j1, "kset": kset, "k_fixed": k_fixed, "k_dyn": k_dyn,
                         "sub_strength": sub_strength, "pair_pred": pair_pred,
                         "yva": yva, "va": va, "Xva": Xva, "Xtr": Xtr, "ytr": ytr}
        per_seed_rows.append(rec)
        C.log(f"seed={seed}: [分组] fixed={rec['auc_fixed']:.4f} dyn={rec['auc_dynamic']:.4f} "
              f"Δ={rec['net_gain']:+.4f} | [记录级] fixed={rec['auc_fixed_recfold']:.4f} "
              f"dyn={rec['auc_dynamic_recfold']:.4f} Δ={rec['net_gain_recfold']:+.4f}")
        if seed == seed0:
            prim = per_seed_rows[-1]
    seq = pd.DataFrame(per_seed_rows)
    C.write_csv(seq, "d_sequential_gain.csv")

    # ---------------- 条件价值排序变化 ----------------
    C.log("条件排名变化（train + val）")
    first_items = np.argsort(-auc_tr)[:TOP_N_AUC_FIRST].tolist()
    shift_tr = conditional_shift(X, ds0.y, first_items, auc_tr)
    shift_tr["split"] = "train"
    val0 = ds0.idx(split="val")
    auc_va = np.array([est.auc_score(X[val0, j], ds0.y[val0]) for j in range(C.N_ITEMS)])
    shift_va = conditional_shift(X[val0], ds0.y[val0], first_items, auc_va)
    shift_va["split"] = "val"
    shift = pd.concat([shift_tr, shift_va], ignore_index=True)
    C.write_csv(shift, "d_conditional_rank_shift.csv")

    # “价值一般却能改变后续排序”的题：全局排名 > 20 但在某个条件里进前 10
    det = shift[(shift["split"] == "train") & (shift["skipped"] == 0)]
    grp = (det.groupby(["item_k", "global_rank"])
           .agg(n_cond_top10=("sub_rank", lambda s: int((s <= 10).sum())),
                n_cond_top5=("sub_rank", lambda s: int((s <= 5).sum())),
                best_sub_rank=("sub_rank", "min"),
                best_sub_auc=("sub_auc", "max"),
                n_cond=("sub_rank", "size"))
           .reset_index())
    grp["promotion"] = grp["global_rank"] - grp["best_sub_rank"]
    # 4 种子复现：每个种子用自己的 train 重算排名变化，看该题是否仍被判为“changer”
    flagged: dict[str, dict[int, tuple[int, int]]] = {}
    for seed in config.SEEDS:
        d = data.get_dataset(seed)
        tr = d.idx(split="train")
        auc_s = np.array([est.auc_score(d.X[tr, j], d.y[tr]) for j in range(C.N_ITEMS)])
        order_s = np.argsort(-auc_s)
        rank_g = np.empty(C.N_ITEMS, dtype=int)
        rank_g[order_s] = np.arange(1, C.N_ITEMS + 1)
        sh = conditional_shift(d.X, d.y, order_s[:TOP_N_AUC_FIRST].tolist(), auc_s)
        sh = sh[sh["skipped"] == 0]
        best = sh.groupby("item_k")["sub_rank"].min()
        for item, br in best.items():
            k = int(item[1:]) - 1
            flagged.setdefault(item, {})[seed] = (int(br), int(rank_g[k]))
    vc = grp.copy()
    vc["seeds_in_top10"] = [
        sum(1 for s in config.SEEDS if flagged.get(it, {}).get(s, (10 ** 6, 0))[0] <= 10)
        for it in vc["item_k"]
    ]
    vc["seeds_global_rank_gt20"] = [
        sum(1 for s in config.SEEDS if flagged.get(it, {}).get(s, (0, 1))[1] > 20)
        for it in vc["item_k"]
    ]
    vc["is_value_changer"] = ((vc["global_rank"] > 20) & (vc["seeds_in_top10"] >= 3)).astype(int)
    vc = vc.sort_values(["is_value_changer", "seeds_in_top10", "promotion"],
                        ascending=[False, False, False])
    C.write_csv(vc, "d_value_changers.csv")

    # ---------------- 图 ----------------
    _plot(shift, seq, picks, auc_tr, j1, prim)

    summary = {
        "j1": C.item_id(j1), "j1_train_auc": float(auc_tr[j1]),
        "kset_size": len(kset), "k_fixed": C.item_id(picks["k_fixed"]),
        "k_dyn_by_value": {f"v{v}": C.item_id(picks["k_dyn"][v]) for v in range(C.N_VALUES)},
        "primary_seed": prim,
        "net_gain_by_seed": {int(r.seed): float(r.net_gain) for r in seq.itertuples()},
        "net_gain_mean": float(seq["net_gain"].mean()),
        "net_gain_min": float(seq["net_gain"].min()),
        "net_gain_max": float(seq["net_gain"].max()),
        "seeds_gain_positive": int((seq["net_gain"] > 0).sum()),
        "seeds_ci_excludes_0": int(((seq["gain_lo"] > 0) | (seq["gain_hi"] < 0)).sum()),
        "oracle_gain_mean": float(seq["oracle_gain"].mean()),
        "random_p95_gain_mean": float(seq["random_p95_gain"].mean()),
        "n_random_ge_dynamic_primary": int(seq.iloc[0]["n_random_ge_dynamic"]),
        "value_changer_top10": vc.head(10)[
            ["item_k", "global_rank", "n_cond_top10", "best_sub_rank", "promotion",
             "seeds_in_top10", "is_value_changer"]
        ].to_dict(orient="records"),
        "n_value_changers": int(vc["is_value_changer"].sum()),
        "fold_mode_note": "主口径 mode=group（StratifiedGroupKFold 按 pattern_hash 分组）；"
                          "*_recfold = 旧口径（记录级 StratifiedKFold）",
        "mode_comparison": {
            "net_gain_by_seed": {
                "group": {int(r.seed): float(r.net_gain) for r in seq.itertuples()},
                "record": {int(r.seed): float(r.net_gain_recfold) for r in seq.itertuples()},
            },
            "net_gain_mean": {"group": float(seq["net_gain"].mean()),
                              "record": float(seq["net_gain_recfold"].mean())},
            "seeds_gain_positive": {"group": int((seq["net_gain"] > 0).sum()),
                                    "record": int((seq["net_gain_recfold"] > 0).sum())},
            "oracle_gain_mean": {"group": float(seq["oracle_gain"].mean()),
                                 "record": float(seq["oracle_gain_recfold"].mean())},
            "auc_fixed_mean": {"group": float(seq["auc_fixed"].mean()),
                               "record": float(seq["auc_fixed_recfold"].mean())},
            "k_fixed": {"group": seq["k_fixed"].tolist(),
                        "record": seq["k_fixed_recfold"].tolist()},
        },
        "env": C.env_report(),
    }
    C.write_json(C.json_ready(summary), "d_sequential_summary.json")
    return summary


def _plot(shift, seq, picks, auc_tr, j1, prim) -> None:
    import matplotlib.pyplot as plt

    from exp01 import viz

    viz.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    d = shift[(shift["split"] == "train") & (shift["item_j"] == C.item_id(j1))
              & (shift["skipped"] == 0)]
    top_items = [C.item_id(j) for j in np.argsort(-auc_tr)[:20]]
    mat = (d.pivot_table(index="item_k", columns="value", values="sub_auc")
           .reindex(top_items))
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="RdYlBu_r", vmin=0.5, vmax=0.95)
    ax.set_xticks(range(C.N_VALUES))
    ax.set_xticklabels([f"S{j1 + 1}={v}\nn={int(d[d['value'] == v]['n_sub'].iloc[0])}"
                        for v in range(C.N_VALUES)], fontsize=7)
    ax.set_yticks(range(len(top_items)))
    ax.set_yticklabels(top_items, fontsize=7)
    ax.set_title(f"条件在 S{j1 + 1}=v 时各题的子组 AUC（train）")
    plt.colorbar(im, ax=ax, fraction=0.035)
    ax.grid(False)
    ax = axes[1]
    x = np.arange(len(seq))
    ax.bar(x, seq["net_gain"], color=["#2980b9" if v > 0 else "#c0392b"
                                     for v in seq["net_gain"]], width=0.55)
    ax.errorbar(x, seq["net_gain"],
                yerr=[seq["net_gain"] - seq["gain_lo"], seq["gain_hi"] - seq["net_gain"]],
                fmt="none", ecolor="#2c3e50", capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(float(seq["oracle_gain"].mean()), color="#16a085", ls="--", lw=1,
               label=f"候选池内事后选择上界均值 {seq['oracle_gain'].mean():+.4f}")
    ax.axhline(float(seq["random_p95_gain"].mean()), color="#e67e22", ls=":", lw=1,
               label=f"随机换题 p95 {seq['random_p95_gain'].mean():+.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(s))[-2:] for s in seq["seed"]], fontsize=8)
    ax.set_xlabel("划分种子（后两位）")
    ax.set_ylabel("净增益 ΔAUC = 动态 − 固定")
    ax.set_title(f"2 题预算（第一题固定 S{j1 + 1}）下“按答案换题”的净增益（95% 聚类 bootstrap CI）")
    ax.legend(fontsize=7)
    fig.tight_layout()
    viz.save(fig, "d_conditional_value_shift.png", sub="d")
    C.log("[FIG ] d_conditional_value_shift.png")


if __name__ == "__main__":
    main()
