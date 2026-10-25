"""训练动态决策树选题模型，并在验证集上调参、选阈值。

只使用训练集与验证集；测试集在 evaluate.py 中一次性使用。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scl90ml.baselines import rank_items_by_auc
from scl90ml.config import (
    ANALYSIS_READY,
    BAL_ACC_TOLERANCE,
    CLASS_WEIGHT_GRID,
    DEPTH_GRID,
    FIXED_K_GRID,
    MIN_LEAF_GRID,
    MODEL_DIR,
    OUTPUT_DIR,
    SEED,
    VAL_FRAC,
    ensure_dirs,
    sha256_file,
)
from scl90ml.data import load_dataset, split_summary
from scl90ml.metrics import binary_metrics, item_stats
from scl90ml.splits import stratified_group_split
from scl90ml.tree_models import (
    evaluate_tree_paths,
    fit_tree,
    select_config,
    split_usage,
    tree_complexity,
    tune_threshold,
)


def main() -> None:
    ensure_dirs()
    df, X, labels = load_dataset()
    y = labels["y"]
    groups = df["pattern_hash"].to_numpy()
    split = stratified_group_split(y, groups, SEED)

    train_mask = split == "train"
    val_mask = split == "val"
    X_tr, y_tr = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    split_table = split_summary(df, split)
    split_table.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)
    pd.DataFrame(
        {
            "record_id": df["record_id"],
            "pattern_hash": groups,
            "pattern_group_size": df["pattern_group_size"],
            "label": y,
            "split": split,
        }
    ).to_csv(OUTPUT_DIR / "splits_main.csv", index=False)

    manifest = {
        "seed": SEED,
        "fractions": {"train": 0.70, "val": VAL_FRAC, "test": 0.15},
        "n_records": int(len(df)),
        "n_pattern_groups": int(len(np.unique(groups))),
        "label": "R0 = C1(total>=70) OR C2(pst>43) OR C3(max factor mean>=1)",
        "analysis_ready_sha256": sha256_file(ANALYSIS_READY),
        "split_counts": split_table.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows: list[dict] = []
    for depth in DEPTH_GRID:
        for leaf in MIN_LEAF_GRID:
            for class_weight in CLASS_WEIGHT_GRID:
                tree = fit_tree(X_tr, y_tr, depth, leaf, class_weight, SEED)
                proba_val = tree.predict_proba(X_val)[:, 1]
                threshold, _ = tune_threshold(proba_val, y_val)
                out = evaluate_tree_paths(tree, X_val, threshold)
                m = binary_metrics(y_val, out["pred"], out["proba"])
                complexity = tree_complexity(tree)
                cost_stats = item_stats(out["cost"])
                rows.append(
                    {
                        "depth": depth,
                        "depth_actual": complexity["depth"],
                        "min_samples_leaf": leaf,
                        "class_weight": class_weight or "none",
                        "threshold": threshold,
                        "val_accuracy": m["accuracy"],
                        "val_sensitivity": m["sensitivity"],
                        "val_specificity": m["specificity"],
                        "val_balanced_accuracy": m["balanced_accuracy"],
                        "val_mcc": m["mcc"],
                        **(item_stats(out["cost"])),
                        "val_items_mean": cost_stats["items_mean"],
                        "val_items_median": cost_stats["items_median"],
                        "val_items_p90": cost_stats["items_p90"],
                        "leaves": complexity["leaves"],
                        "used_features": complexity["used_features"],
                    }
                )

    grid = pd.DataFrame(rows)
    grid = grid.sort_values(
        ["val_balanced_accuracy", "val_items_mean"], ascending=[False, True]
    ).reset_index(drop=True)
    grid.to_csv(OUTPUT_DIR / "tree_grid.csv", index=False)

    chosen = select_config(rows, BAL_ACC_TOLERANCE)
    max_depth = chosen["depth"]
    min_leaf = chosen["min_samples_leaf"]
    class_weight = None if chosen["class_weight"] == "none" else chosen["class_weight"]
    threshold = float(chosen["threshold"])

    train_tree = fit_tree(X_tr, y_tr, max_depth, min_leaf, class_weight, SEED)
    final_tree = fit_tree(
        np.vstack([X_tr, X_val]),
        np.concatenate([y_tr, y_val]),
        max_depth,
        min_leaf,
        class_weight,
        SEED,
    )

    joblib.dump(final_tree, MODEL_DIR / "dynamic_tree.joblib")
    joblib.dump(train_tree, MODEL_DIR / "dynamic_tree_trainfit.joblib")

    item_order = rank_items_by_auc(X_tr, y_tr)
    (MODEL_DIR / "fixed_order.json").write_text(
        json.dumps({"order": item_order, "k_grid": FIXED_K_GRID}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    config = {
        "seed": SEED,
        "selected": {
            "max_depth": max_depth,
            "min_samples_leaf": min_leaf,
            "class_weight": class_weight,
            "threshold": threshold,
        },
        "selection_rule": (
            f"在验证集平衡准确率不低于最优值 {BAL_ACC_TOLERANCE} 的配置中，"
            "选择平均提问题数最少者；再平局取更浅、叶节点更大。阈值按验证集平衡准确率选取。"
        ),
        "train_fit_val_metrics": {
            "balanced_accuracy": chosen["val_balanced_accuracy"],
            "accuracy": chosen["val_accuracy"],
            "sensitivity": chosen["val_sensitivity"],
            "specificity": chosen["val_specificity"],
            "items_mean": chosen["val_items_mean"],
        },
        "tree_complexity": tree_complexity(final_tree),
        "train_tree_complexity": tree_complexity(train_tree),
        "split_usage": split_usage(final_tree),
        "threshold_source": "validation split, tree fit on training records only",
        "final_fit": "train + validation records (test never touched)",
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
    }
    (MODEL_DIR / "train_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("split summary")
    print(split_table.to_string(index=False))
    print("\nselected config:")
    print(json.dumps(config["selected"], ensure_ascii=False))
    print(json.dumps(config["train_fit_val_metrics"], ensure_ascii=False))
    print("tree:", config["tree_complexity"])
    print("\ntop 10 grid rows:")
    print(
        grid.head(10)[
            [
                "depth",
                "min_samples_leaf",
                "class_weight",
                "threshold",
                "val_balanced_accuracy",
                "val_sensitivity",
                "val_specificity",
                "val_items_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
