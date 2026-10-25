"""离线动态选题回放、基线与对照评估。

测试集只在本脚本中使用；所有阈值与超参均来自训练/验证阶段。
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from scl90ml.baselines import bound_arrays, fit_fixed_lr, fixed_lr_proba
from scl90ml.config import (
    BAL_ACC_TOLERANCE,
    BASE_DIR,
    FIXED_ORDER,
    BALANCED_ORDER,
    FIG_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    SEED,
    ensure_dirs,
)
from scl90ml.data import load_dataset
from scl90ml.metrics import binary_metrics, item_stats, threshold_sweep
from scl90ml.replay import AnswerGuard, replay_fixed, replay_tree
from scl90ml.splits import first_record_per_group, random_record_split, stratified_group_split
from scl90ml.tree_models import (
    evaluate_tree_paths,
    fit_tree,
    node_depths,
    split_usage,
    tune_threshold,
)

DEPTH_CANDIDATES = [3, 4, 5, 6, 8, 10, 12, None]
LEAF_CANDIDATES = [20, 50, 100, 200]
WEIGHT_CANDIDATES = [None, "balanced"]


def make_row(
    split: str,
    method: str,
    params: str,
    y: np.ndarray,
    pred: np.ndarray,
    proba: np.ndarray,
    cost: np.ndarray,
    threshold: float | None = None,
) -> dict:
    m = binary_metrics(y, pred, proba)
    s = item_stats(cost)
    row = {
        "split": split,
        "method": method,
        "params": params,
        "threshold": threshold,
        "cost_is_constant": False,
    }
    row.update(m)
    row.update(s)
    return row


def path_stats(paths: list[dict], y: np.ndarray, pred: np.ndarray) -> dict:
    seqs = [tuple(p["items"]) for p in paths]
    counts = Counter(seqs)
    first = Counter(s[0] for s in seqs if s)
    per_item: Counter = Counter()
    for seq in seqs:
        per_item.update(set(seq))
    n = len(seqs)
    positive_seqs = [s for s, yy in zip(seqs, y) if yy == 1]
    return {
        "n_test": n,
        "unique_paths": len(counts),
        "unique_paths_positive": len(set(positive_seqs)),
        "most_common_path": list(counts.most_common(1)[0][0]) if counts else [],
        "most_common_path_n": counts.most_common(1)[0][1] if counts else 0,
        "most_common_path_share": counts.most_common(1)[0][1] / n if n else 0.0,
        "unique_first_items": len(first),
        "top_first_items": [
            {"item": int(item) + 1, "n": int(c), "share": c / n} for item, c in first.most_common(10)
        ],
        "mean_distinct_items": float(np.mean([p["distinct_items"] for p in paths])),
        "mean_path_steps": float(np.mean([len(p["items"]) for p in paths])),
        "mean_steps_positive": float(np.mean([len(p["items"]) for p, yy in zip(paths, y) if yy == 1])),
        "mean_steps_negative": float(np.mean([len(p["items"]) for p, yy in zip(paths, y) if yy == 0])),
        "item_frequency": [
            {"item": int(item) + 1, "n": int(c), "share": c / n}
            for item, c in per_item.most_common(90)
        ],
        "top_paths": [
            {"path": [int(x) + 1 for x in seq], "n": int(c), "share": c / n}
            for seq, c in counts.most_common(10)
        ],
    }


def sample_paths(paths: list[dict], idx: np.ndarray, y: np.ndarray, df: pd.DataFrame, threshold: float) -> dict:
    pred = np.array([p["proba"][1] >= threshold for p in paths]).astype(int)
    out = {}
    for group in ("tp", "fn", "tn", "fp"):
        if group == "tp":
            mask = (y == 1) & (pred == 1)
        elif group == "fn":
            mask = (y == 1) & (pred == 0)
        elif group == "tn":
            mask = (y == 0) & (pred == 0)
        else:
            mask = (y == 0) & (pred == 1)
        pick = np.where(mask)[0][:3]
        out[group] = []
        for i in pick:
            gi = int(idx[i])
            row = df.iloc[gi]
            out[group].append(
                {
                    "sample_id": f"test-{group}-{len(out[group]) + 1}",
                    "true_label": int(y[i]),
                    "pred": int(pred[i]),
                    "proba_positive": float(paths[i]["proba"][1]),
                    "threshold": threshold,
                    "cost": int(paths[i]["distinct_items"]),
                    "steps": [
                        {"item": int(item) + 1, "answer": int(ans)}
                        for item, ans in zip(paths[i]["items"], paths[i]["answers"])
                    ],
                    "posthoc_total": int(row["r0_total"]),
                    "posthoc_pst": int(row["r0_pst"]),
                    "posthoc_max_factor_mean": float(row["r0_max_factor_mean"]),
                }
            )
    return out


def dynamic_gap(
    train_tree,
    final_tree,
    threshold: float,
    X: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for model_name, tree in (("dynamic_trainfit", train_tree), ("dynamic_final", final_tree)):
        for name in ("train", "val", "test"):
            mask = split == name
            out = evaluate_tree_paths(tree, X[mask], threshold)
            m = binary_metrics(y[mask], out["pred"], out["proba"])
            rows.append(
                {
                    "model": model_name,
                    "split": name,
                    "n": int(mask.sum()),
                    "accuracy": m["accuracy"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "items_mean": float(out["cost"].mean()),
                }
            )
    return pd.DataFrame(rows)


def matched_threshold(proba: np.ndarray, y: np.ndarray, target_sens: float) -> float | None:
    """在验证集上选满足灵敏度目标且特异度最高的阈值。"""
    candidates = np.round(np.unique(proba), 5)
    candidates = np.unique(np.concatenate(([0.001], candidates, [0.999])))
    best = None
    for t in candidates:
        m = binary_metrics(y, proba >= t)
        if m["sensitivity"] >= target_sens:
            key = (m["specificity"], t)
            if best is None or key > best[0]:
                best = (key, float(t))
    return None if best is None else best[1]


def evaluate_on_split(
    name: str,
    idx: dict,
    X,
    y,
    item_order,
    k_grid,
    final_tree,
    threshold,
    include_tree_baseline: bool = True,
):
    results = []
    predictions: dict[str, dict] = {}
    X_tr, y_tr = X[idx["train"]], y[idx["train"]]
    X_val, y_val = X[idx["val"]], y[idx["val"]]
    X_te, y_te = X[idx["test"]], y[idx["test"]]

    # A. 完整问卷参考行（标签即预测，仅作上限参照）
    full_cost = np.full(len(y_te), 90, dtype=int)
    results.append(
        make_row(name, "A_full_90", "complete questionnaire", y_te, y_te, y_te.astype(float), full_cost, None)
    )
    predictions["A_full_90"] = {"pred": y_te, "proba": y_te.astype(float), "cost": full_cost}

    # B1. 固定题序 + 逻辑回归
    val_bal = {}
    for k in k_grid:
        model = fit_fixed_lr(X_tr, y_tr, item_order, k, SEED)
        pv = fixed_lr_proba(model, X_val, item_order, k)
        t, _ = tune_threshold(pv, y_val)
        pt = fixed_lr_proba(model, X_te, item_order, k)
        pred = (pt >= t).astype(int)
        cost = np.full(len(y_te), k, dtype=int)
        m = binary_metrics(y_val, pv >= t)
        val_bal[k] = m["balanced_accuracy"]
        results.append(make_row(name, "B1_fixed_lr", f"K={k}", y_te, pred, pt, cost, t))
        predictions[f"B1_fixed_lr_K{k}"] = {"pred": pred, "proba": pt, "cost": cost}

    # B2. 固定题序 + 决策树
    cols = [item - 1 for item in item_order]
    for k in (k_grid if include_tree_baseline else []):
        X_tr_k = X_tr[:, cols[:k]]
        X_val_k = X_val[:, cols[:k]]
        X_te_k = X_te[:, cols[:k]]
        best = None
        for depth in DEPTH_CANDIDATES:
            if depth is not None and depth > k:
                continue
            for leaf in LEAF_CANDIDATES:
                for weight in WEIGHT_CANDIDATES:
                    tree = fit_tree(X_tr_k, y_tr, depth, leaf, weight, SEED)
                    pv = tree.predict_proba(X_val_k)[:, 1]
                    t, _ = tune_threshold(pv, y_val)
                    m = binary_metrics(y_val, pv >= t, pv)
                    if best is None or m["balanced_accuracy"] > best[0]["balanced_accuracy"]:
                        best = (m, tree, t, depth, leaf, weight)
        m, tree, t, depth, leaf, weight = best
        pt = tree.predict_proba(X_te_k)[:, 1]
        pred = (pt >= t).astype(int)
        cost = np.full(len(y_te), k, dtype=int)
        results.append(
            make_row(
                name,
                "B2_fixed_tree",
                f"K={k};depth={depth};leaf={leaf};weight={weight or 'none'}",
                y_te,
                pred,
                pt,
                cost,
                t,
            )
        )
        predictions[f"B2_fixed_tree_K{k}"] = {"pred": pred, "proba": pt, "cost": cost}

    # C. 动态决策树
    out = evaluate_tree_paths(final_tree, X_te, threshold)
    results.append(
        make_row(
            name,
            "C_dynamic_tree",
            f"depth={int(final_tree.get_depth())};leaves={final_tree.get_n_leaves()};threshold={threshold}",
            y_te,
            out["pred"],
            out["proba"],
            out["cost"],
            threshold,
        )
    )
    predictions["C_dynamic_tree"] = out

    # D. 确定性上下界早停
    for order_name, order in (("fixed", FIXED_ORDER), ("balanced", BALANCED_ORDER)):
        costs, labels = bound_arrays(X_te, order)
        results.append(
            make_row(
                name,
                "D_bound_early_stop",
                f"order={order_name}",
                y_te,
                labels,
                labels.astype(float),
                costs,
                None,
            )
        )
        predictions[f"D_bound_{order_name}"] = {"pred": labels, "proba": labels.astype(float), "cost": costs}

    return results, predictions, val_bal


def main() -> None:
    ensure_dirs()
    df, X, labels = load_dataset()
    y = labels["y"]
    groups = df["pattern_hash"].to_numpy()

    cfg = json.loads((MODEL_DIR / "train_config.json").read_text(encoding="utf-8"))
    threshold = float(cfg["selected"]["threshold"])
    final_tree = joblib.load(MODEL_DIR / "dynamic_tree.joblib")
    train_tree = joblib.load(MODEL_DIR / "dynamic_tree_trainfit.joblib")
    order_data = json.loads((MODEL_DIR / "fixed_order.json").read_text(encoding="utf-8"))
    item_order = order_data["order"]
    k_grid = order_data["k_grid"]

    split_main = stratified_group_split(y, groups, SEED)
    saved = pd.read_csv(OUTPUT_DIR / "splits_main.csv")
    if not np.array_equal(saved["split"].to_numpy(), split_main):
        raise RuntimeError("recomputed split differs from saved split")

    all_results = []
    main_predictions: dict[str, dict] = {}
    main_val_bal: dict[int, float] = {}
    idx = {name: np.where(split_main == name)[0] for name in ("train", "val", "test")}

    rows, preds, val_bal = evaluate_on_split("main", idx, X, y, item_order, k_grid, final_tree, threshold)
    all_results.extend(rows)
    main_predictions.update(preds)
    main_val_bal.update(val_bal)

    # 推广差异：训练集拟合 vs 训练+验证拟合
    gap = dynamic_gap(train_tree, final_tree, threshold, X, y, split_main)
    gap.to_csv(OUTPUT_DIR / "generalization_gap.csv", index=False)

    test_pos = idx["test"]
    dyn_paths = main_predictions["C_dynamic_tree"]["paths"]
    per_record = pd.DataFrame(
        {
            "record_id": saved["record_id"].to_numpy()[test_pos],
            "y_true": y[test_pos],
            "y_pred": main_predictions["C_dynamic_tree"]["pred"],
            "proba": main_predictions["C_dynamic_tree"]["proba"],
            "n_items": [p["distinct_items"] for p in dyn_paths],
            "leaf_id": [p["leaf_id"] for p in dyn_paths],
            "items": [" ".join(str(i + 1) for i in p["items"]) for p in dyn_paths],
            "answers": [" ".join(str(a) for a in p["answers"]) for p in dyn_paths],
        }
    )
    per_record.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # 敏感性：普通随机划分 / 去重划分
    sensitivity_rows = []
    for scheme, split_vec in (
        ("S2_random", random_record_split(y, SEED)),
        ("S3_dedup", None),
    ):
        if scheme == "S3_dedup":
            keep = first_record_per_group(groups)
            sub_split = stratified_group_split(y[keep], groups[keep], SEED)
            sub_idx = {
                name: keep[sub_split == name] for name in ("train", "val", "test")
            }
        else:
            sub_idx = {
                name: np.where(split_vec == name)[0] for name in ("train", "val", "test")
            }
        rows, _, _ = evaluate_on_split(
            scheme, sub_idx, X, y, item_order, k_grid, final_tree, threshold,
            include_tree_baseline=False,
        )
        sensitivity_rows.extend(rows)
    all_results.extend(sensitivity_rows)

    results = pd.DataFrame(all_results)
    results.to_csv(OUTPUT_DIR / "results.csv", index=False)
    results.to_csv(BASE_DIR / "results.csv", index=False)

    # 动态树路径与错误分析（主划分测试集）
    test_idx = idx["test"]
    dyn = main_predictions["C_dynamic_tree"]
    paths = dyn["paths"]
    stats = path_stats(paths, y[test_idx], dyn["pred"])
    usage = split_usage(final_tree)
    stats["tree_split_usage"] = [{"item": item, "n": n} for item, n in usage.items()]
    stats["tree_root_item"] = int(final_tree.tree_.feature[0]) + 1
    stats["tree_depth"] = int(final_tree.get_depth())
    stats["tree_leaves"] = int(final_tree.get_n_leaves())
    stats["tree_used_features"] = len(usage)
    stats["sample_paths"] = sample_paths(paths, test_idx, y[test_idx], df, threshold)
    (OUTPUT_DIR / "path_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    freq = pd.DataFrame(stats["item_frequency"])
    freq["in_tree_split"] = freq["item"].map(usage).fillna(0).astype(int)
    freq.to_csv(OUTPUT_DIR / "item_frequency.csv", index=False)

    err_mask = dyn["pred"] != y[test_idx]
    errors = []
    for i in np.where(err_mask)[0]:
        gi = int(test_idx[i])
        row = df.iloc[gi]
        errors.append(
            {
                "record_id": int(row["record_id"]),
                "true_label": int(y[gi]),
                "pred": int(dyn["pred"][i]),
                "proba": float(dyn["proba"][i]),
                "cost": int(dyn["cost"][i]),
                "total": int(row["r0_total"]),
                "pst": int(row["r0_pst"]),
                "max_factor_mean": float(row["r0_max_factor_mean"]),
                "all_zero": int(row["all_zero"]),
            }
        )
    pd.DataFrame(errors).to_csv(OUTPUT_DIR / "errors.csv", index=False)

    # 匹配工作点：在验证集上按灵敏度目标选阈值，再看测试集题量
    matched = []
    X_tr, y_tr = X[idx["train"]], y[idx["train"]]
    X_val, y_val = X[idx["val"]], y[idx["val"]]
    X_te, y_te = X[idx["test"]], y[idx["test"]]
    for target in (0.85, 0.90, 0.95):
        for k in k_grid:
            model = fit_fixed_lr(X_tr, y_tr, item_order, k, SEED)
            pv = fixed_lr_proba(model, X_val, item_order, k)
            t = matched_threshold(pv, y_val, target)
            if t is None:
                continue
            pt = fixed_lr_proba(model, X_te, item_order, k)
            m = binary_metrics(y_te, pt >= t)
            matched.append(
                {
                    "method": "B1_fixed_lr",
                    "k": k,
                    "target_sensitivity": target,
                    "threshold": t,
                    "test_sensitivity": m["sensitivity"],
                    "test_specificity": m["specificity"],
                    "test_balanced_accuracy": m["balanced_accuracy"],
                    "items_mean": float(k),
                }
            )
        out_train = evaluate_tree_paths(train_tree, X_val, threshold)
        t_dyn = matched_threshold(out_train["proba"], y_val, target)
        out_test = evaluate_tree_paths(final_tree, X_te, threshold)
        if t_dyn is None:
            continue
        m = binary_metrics(y_te, out_test["proba"] >= t_dyn)
        matched.append(
            {
                "method": "C_dynamic_tree",
                "k": float(out_test["cost"].mean()),
                "target_sensitivity": target,
                "threshold": t_dyn,
                "test_sensitivity": m["sensitivity"],
                "test_specificity": m["specificity"],
                "test_balanced_accuracy": m["balanced_accuracy"],
                "items_mean": float(out_test["cost"].mean()),
            }
        )
    pd.DataFrame(matched).to_csv(OUTPUT_DIR / "matched_operating_points.csv", index=False)

    # 等性能所需的最小固定 K（用验证集判定，不用测试集）
    dyn_val_bal = cfg["train_fit_val_metrics"]["balanced_accuracy"]
    iso = []
    for k in k_grid:
        iso.append(
            {
                "k": k,
                "val_balanced_accuracy": main_val_bal[k],
                "gap_to_dynamic": dyn_val_bal - main_val_bal[k],
                "meets_dynamic_minus_tolerance": main_val_bal[k] >= dyn_val_bal - BAL_ACC_TOLERANCE,
            }
        )
    pd.DataFrame(iso).to_csv(OUTPUT_DIR / "iso_performance_k.csv", index=False)

    # 测试集唯一模式子集（排除重复模式在测试集内的权重放大）
    uniq_first = {}
    for name, store in main_predictions.items():
        sub = test_idx
        frame = pd.DataFrame({"rid": df["record_id"].to_numpy()[test_idx], "hash": groups[test_idx]})
        first_pos = frame.groupby("hash", sort=False).head(1).index.to_numpy()
        pos = np.searchsorted(sub, [frame.loc[i, "rid"] for i in first_pos])
        pos = pos[np.argsort(pos)]
        m = binary_metrics(y_te[pos], store["pred"][pos], store["proba"][pos])
        uniq_first[name] = {
            "n": int(len(pos)),
            "accuracy": m["accuracy"],
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "balanced_accuracy": m["balanced_accuracy"],
            "items_mean": float(store["cost"][pos].mean()),
        }
    (OUTPUT_DIR / "unique_pattern_subset.json").write_text(
        json.dumps(uniq_first, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    make_figures(final_tree, results, paths, y_te, dyn["cost"])

    from scl90ml.report import write_report

    write_report(
        results=results,
        cfg=cfg,
        stats=stats,
        gap=gap,
        matched=matched,
        iso=pd.DataFrame(iso),
        unique_subset=uniq_first,
        df=df,
        k_grid=k_grid,
        item_order=item_order,
    )
    print("evaluated", len(results), "result rows")
    print(results[results["split"] == "main"][
        ["method", "params", "accuracy", "sensitivity", "specificity", "balanced_accuracy", "items_mean"]
    ].to_string(index=False))


def make_figures(final_tree, results, paths, y_te, costs) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    fig, ax = plt.subplots(figsize=(18, 10))
    plot_tree(
        final_tree,
        max_depth=3,
        feature_names=[f"Q{i}" for i in range(1, 91)],
        class_names=["negative", "positive"],
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Dynamic selection tree (top 3 levels)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tree_top3.png", dpi=160)
    plt.close(fig)

    main = results[results["split"] == "main"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, marker in (("B1_fixed_lr", "o"), ("B2_fixed_tree", "s"), ("C_dynamic_tree", "*")):
        sub = main[main["method"] == method]
        if sub.empty:
            continue
        ax.scatter(sub["items_mean"], sub["balanced_accuracy"], label=method, marker=marker, alpha=0.8)
    ax.set_xlabel("mean items asked")
    ax.set_ylabel("balanced accuracy (test)")
    ax.set_title("Cost vs balanced accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cost_vs_balanced_accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(costs, bins=np.arange(0, 21) - 0.5, edgecolor="black", alpha=0.8)
    ax.set_xlabel("items asked")
    ax.set_ylabel("test records")
    ax.set_title("Dynamic tree: items asked distribution")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cost_distribution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
