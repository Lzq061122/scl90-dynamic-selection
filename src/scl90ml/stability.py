"""多划分 × 多种子 × 标签口径的稳健性补充实验。

固定候选集合（深度/叶大小、固定题量 K）在每个种子的验证集上重选，
所有决策只用训练集与验证集；测试集仅用于报告配对差。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .baselines import fit_fixed_lr, fixed_lr_proba, rank_items_by_auc
from .config import BAL_ACC_TOLERANCE, C1_TOTAL_THRESHOLD, C2_PST_THRESHOLD, C3_FACTOR_THRESHOLD
from .metrics import binary_metrics
from .splits import first_record_per_group, random_record_split, stratified_group_split
from .tree_models import evaluate_tree_paths, fit_tree, metrics_with_cost, tune_threshold

DEPTH_GRID = (8, 10, 12)
LEAF_GRID = (10, 50)
K_GRID = (6, 8, 10, 12)
SCHEMES = ("group", "random", "dedup")
VERSIONS = ("R0", "R_inclusive", "R_strict")


def label_for(components: dict, version: str) -> np.ndarray:
    total = components["total"]
    pst = components["pst"]
    mf = components["max_factor_mean"]
    if version == "R0":
        c1, c2, c3 = total >= C1_TOTAL_THRESHOLD, pst > C2_PST_THRESHOLD, mf >= C3_FACTOR_THRESHOLD
    elif version == "R_inclusive":
        c1, c2, c3 = total >= C1_TOTAL_THRESHOLD, pst >= C2_PST_THRESHOLD, mf >= C3_FACTOR_THRESHOLD
    elif version == "R_strict":
        c1, c2, c3 = total > C1_TOTAL_THRESHOLD, pst > C2_PST_THRESHOLD, mf > C3_FACTOR_THRESHOLD
    else:
        raise ValueError(f"unknown label version: {version}")
    return (c1 | c2 | c3).astype(np.int64)


def _split_for(df: pd.DataFrame, y: np.ndarray, scheme: str, seed: int):
    if scheme == "group":
        return stratified_group_split(y, df["pattern_hash"].to_numpy(), seed), np.ones(len(df), dtype=bool)
    if scheme == "random":
        return random_record_split(y, seed), np.ones(len(df), dtype=bool)
    if scheme == "dedup":
        keep = first_record_per_group(df["pattern_hash"].to_numpy())
        mask = np.zeros(len(df), dtype=bool)
        mask[keep] = True
        sub = stratified_group_split(y[keep], df["pattern_hash"].to_numpy()[keep], seed)
        return sub, mask
    raise ValueError(f"unknown scheme: {scheme}")


def _fit_dynamic(X, y, split, seed):
    rows = []
    val = split == "val"
    for depth in DEPTH_GRID:
        for leaf in LEAF_GRID:
            tree = fit_tree(X[split == "train"], y[split == "train"], depth, leaf, "balanced", seed)
            proba = tree.predict_proba(X[val])[:, 1]
            thr, _ = tune_threshold(proba, y[val])
            m = binary_metrics(y[val], (proba >= thr).astype(int), proba)
            val_items = float(evaluate_tree_paths(tree, X[val], thr)["cost"].mean())
            rows.append(
                {
                    "depth": depth,
                    "leaf": leaf,
                    "tree": tree,
                    "thr": thr,
                    "val_bal": m["balanced_accuracy"],
                    "val_items": val_items,
                }
            )
    best = max(r["val_bal"] for r in rows)
    eligible = [r for r in rows if r["val_bal"] >= best - BAL_ACC_TOLERANCE]
    chosen = sorted(eligible, key=lambda r: (r["val_items"], -r["val_bal"], r["depth"], -r["leaf"]))[0]
    return chosen


def _fit_fixed(X, y, split, seed):
    order = rank_items_by_auc(X[split == "train"], y[split == "train"])
    rows = []
    for k in K_GRID:
        model = fit_fixed_lr(X[split == "train"], y[split == "train"], order, k, seed)
        proba = fixed_lr_proba(model, X[split == "val"], order, k)
        thr, _ = tune_threshold(proba, y[split == "val"])
        m = binary_metrics(y[split == "val"], (proba >= thr).astype(int), proba)
        rows.append({"k": k, "model": model, "thr": thr, "val_bal": m["balanced_accuracy"]})
    return order, rows


def run(seeds: list[int], schemes=SCHEMES, versions=VERSIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .data import load_dataset

    df, X, comp = load_dataset()
    runs: list[dict] = []
    for version in versions:
        y_all = label_for(comp, version)
        df = df.assign(label=y_all)
        for scheme in schemes:
            if version != "R0" and scheme != "group":
                continue
            for seed in seeds:
                split, mask = _split_for(df, y_all, scheme, seed)
                d = df.loc[mask]
                Xs, ys, ss = X[mask], y_all[mask], split
                dyn = _fit_dynamic(Xs, ys, ss, seed)
                test_proba = dyn["tree"].predict_proba(Xs[ss == "test"])[:, 1]
                out = evaluate_tree_paths(dyn["tree"], Xs[ss == "test"], dyn["thr"])
                md = metrics_with_cost(ys[ss == "test"], out)
                runs.append(
                    {
                        "label_version": version,
                        "scheme": scheme,
                        "seed": seed,
                        "method": "dynamic",
                        "params": f"depth={dyn['depth']},leaf={dyn['leaf']}",
                        "n_test": int((ss == "test").sum()),
                        "items_mean": md["items_mean"],
                        "accuracy": md["accuracy"],
                        "sensitivity": md["sensitivity"],
                        "specificity": md["specificity"],
                        "balanced_accuracy": md["balanced_accuracy"],
                        "auroc": md["auroc"],
                        "val_balanced_accuracy": dyn["val_bal"],
                        "n_positive": int(ys[ss == "test"].sum()),
                    }
                )

                order, fixed_rows = _fit_fixed(Xs, ys, ss, seed)
                eligible = [r for r in fixed_rows if r["val_bal"] >= dyn["val_bal"] - BAL_ACC_TOLERANCE]
                pool = eligible if eligible else fixed_rows
                pick = min(pool, key=lambda r: (r["k"], -r["val_bal"]))
                proba = fixed_lr_proba(pick["model"], Xs[ss == "test"], order, pick["k"])
                mf = binary_metrics(ys[ss == "test"], (proba >= pick["thr"]).astype(int), proba)
                runs.append(
                    {
                        "label_version": version,
                        "scheme": scheme,
                        "seed": seed,
                        "method": "fixed",
                        "params": f"k={pick['k']}",
                        "n_test": int((ss == "test").sum()),
                        "items_mean": float(pick["k"]),
                        "accuracy": mf["accuracy"],
                        "sensitivity": mf["sensitivity"],
                        "specificity": mf["specificity"],
                        "balanced_accuracy": mf["balanced_accuracy"],
                        "auroc": mf["auroc"],
                        "val_balanced_accuracy": pick["val_bal"],
                        "n_positive": int(ys[ss == "test"].sum()),
                    }
                )
    return pd.DataFrame(runs), summarize(pd.DataFrame(runs))


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (version, scheme), g in runs.groupby(["label_version", "scheme"], sort=False):
        d = g[g.method == "dynamic"].set_index("seed")
        f = g[g.method == "fixed"].set_index("seed")
        common = d.index.intersection(f.index)
        diff = (d.loc[common, "balanced_accuracy"] - f.loc[common, "balanced_accuracy"]).to_numpy()
        n = len(diff)
        half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        rows.append(
            {
                "label_version": version,
                "scheme": scheme,
                "n_seeds": n,
                "dyn_bal_mean": float(d.loc[common, "balanced_accuracy"].mean()),
                "dyn_bal_sd": float(d.loc[common, "balanced_accuracy"].std(ddof=1)),
                "fixed_bal_mean": float(f.loc[common, "balanced_accuracy"].mean()),
                "fixed_bal_sd": float(f.loc[common, "balanced_accuracy"].std(ddof=1)),
                "diff_mean": float(diff.mean()),
                "diff_sd": float(diff.std(ddof=1)),
                "diff_ci_low": float(diff.mean() - half),
                "diff_ci_high": float(diff.mean() + half),
                "dyn_wins": int((diff > 0).sum()),
                "dyn_items_mean": float(d.loc[common, "items_mean"].mean()),
                "fixed_items_mean": float(f.loc[common, "items_mean"].mean()),
            }
        )
    return pd.DataFrame(rows)
