"""P5：稳健性区间、错误机制、全零答卷敏感性与停止时机分布。

只做汇总与诊断，不重新训练任何模型：动态轨迹直接复用 Phase 2 缓存，
固定轨迹复用同一缓存里的 FS。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from p21.config import (  # noqa: E402
    OUTPUT_DIR,
    PHASE2_OUTPUT,
    SEEDS,
    SPEC_FLOOR,
    ensure_dirs,
)
from p21.stop_semantics import apply_stop, rule_from_dict  # noqa: E402

from p2.labels import compute_label_versions  # noqa: E402
from scl90ml.config import (  # noqa: E402
    C1_TOTAL_THRESHOLD,
    C2_PST_THRESHOLD,
    C3_FACTOR_THRESHOLD,
    FACTOR_ITEMS,
    MAIN_FACTORS,
)
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.metrics import binary_metrics  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

N_BOOT = 10000
PAIRS = (
    ("dynamic-S3", "fixed-S3"),
    ("dynamic-S1", "fixed-S1"),
    ("dynamic-S3", "dynamic-S1"),
)


def _boot_ci(diff: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_differences(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = summary[summary["target"] == 0.90]
    for left, right in PAIRS:
        lt, lm = left.split("-")
        rt, rm = right.split("-")
        a = base[(base["traj"] == lt) & (base["mode"] == lm) & base["feasible_val"]]
        b = base[(base["traj"] == rt) & (base["mode"] == rm) & base["feasible_val"]]
        merged = a.merge(b, on="seed", suffixes=("_a", "_b"))
        for metric in ("test_cost_mean", "test_recall", "test_specificity", "test_balanced_accuracy"):
            diff = (merged[f"{metric}_a"] - merged[f"{metric}_b"]).to_numpy(dtype=float)
            mean, lo, hi = _boot_ci(diff, seed=hash((left, right, metric)) % (2**32))
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "metric": metric,
                    "n_pairs": len(diff),
                    "diff_mean": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "crosses_zero": bool(lo <= 0 <= hi),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    df, X, _ = load_dataset()
    labels = compute_label_versions(X)
    y0 = labels["R0"]
    groups = df["pattern_hash"].to_numpy()

    summary = pd.read_csv(OUTPUT_DIR / "p1_policy_summary_rob.csv")
    pairs = paired_differences(summary)
    pairs.to_csv(OUTPUT_DIR / "p5_paired_ci.csv", index=False, encoding="utf-8-sig")

    # ---- 主划分上的错误机制 ----
    seed = SEEDS[0]
    names = stratified_group_split(y0, groups, seed=seed)
    te = np.where(names == "test")[0]
    cache = np.load(PHASE2_OUTPUT / f"rob_cache_{seed}.npz")
    PS_te = cache["PS_te"]
    row = summary[
        (summary["seed"] == seed)
        & (summary["traj"] == "dynamic")
        & (summary["mode"] == "S3")
        & (summary["target"] == 0.90)
    ].iloc[0]
    cfg = json.loads(row["cfg"])
    rule = rule_from_dict(cfg)
    cost, pred, reason = apply_stop(PS_te, rule)
    y_te = y0[te]
    m = binary_metrics(y_te, pred)

    X_te = X[te]
    total = X_te.sum(axis=1)
    positive_items = (X_te >= 2).sum(axis=1)
    factor_means = np.column_stack(
        [X_te[:, np.array(FACTOR_ITEMS[name]) - 1].mean(axis=1) for name in MAIN_FACTORS]
    )
    max_factor = factor_means.max(axis=1)
    c1 = total >= C1_TOTAL_THRESHOLD
    c2 = positive_items > C2_PST_THRESHOLD
    c3 = max_factor >= C3_FACTOR_THRESHOLD
    n_rules = c1.astype(int) + c2.astype(int) + c3.astype(int)

    fn = (y_te == 1) & (pred == 0)
    fp = (y_te == 0) & (pred == 1)
    tp = (y_te == 1) & (pred == 1)

    mech = {
        "n_test": int(len(y_te)),
        "n_pos": int(y_te.sum()),
        "recall": m["sensitivity"],
        "specificity": m["specificity"],
        "n_fn": int(fn.sum()),
        "n_fp": int(fp.sum()),
        "fn_single_rule": int((n_rules[fn] == 1).sum()),
        "fn_mean_cost": float(cost[fn].mean()) if fn.any() else 0.0,
        "fn_early_negative_rate": float((reason[fn] == 3).mean()) if fn.any() else 0.0,
        "fn_budget_rate": float((reason[fn] == 1).mean()) if fn.any() else 0.0,
        "fn_mean_total": float(total[fn].mean()) if fn.any() else 0.0,
        "fn_mean_max_factor": float(max_factor[fn].mean()) if fn.any() else 0.0,
        "fn_band_total_70_79": int(((total[fn] >= 70) & (total[fn] < 80)).sum()),
        "fn_band_pst_44_48": int(((positive_items[fn] >= 44) & (positive_items[fn] <= 48)).sum()),
        "fn_band_factor_1_0_1_1": int(
            ((max_factor[fn] >= 1.0) & (max_factor[fn] < 1.1)).sum()
        ),
        "fp_mean_cost": float(cost[fp].mean()) if fp.any() else 0.0,
        "fp_cost_le3_rate": float((cost[fp] <= 3).mean()) if fp.any() else 0.0,
        "fp_early_positive_rate": float((reason[fp] == 2).mean()) if fp.any() else 0.0,
        "fp_mean_total": float(total[fp].mean()) if fp.any() else 0.0,
        "tp_mean_cost": float(cost[tp].mean()) if tp.any() else 0.0,
    }
    pd.DataFrame([mech]).to_csv(
        OUTPUT_DIR / "p5_error_mechanism.csv", index=False, encoding="utf-8-sig"
    )

    # ---- 停止时机分布 ----
    timing = pd.DataFrame({"cost": cost, "reason": reason, "y": y_te})
    dist = (
        timing.groupby(["cost", "reason"]).size().rename("n").reset_index()
    )
    dist.to_csv(OUTPUT_DIR / "p5_stop_timing.csv", index=False, encoding="utf-8-sig")

    # ---- 全零答卷敏感性 ----
    zero_mask = X.sum(axis=1) == 0
    zero_in_test = zero_mask[te]
    keep = ~zero_in_test
    m_no_zero = binary_metrics(y_te[keep], pred[keep])
    zero_rec = {
        "n_total": int(len(X)),
        "n_zero_total": int(zero_mask.sum()),
        "n_zero_test": int(zero_in_test.sum()),
        "zero_test_pos": int(y_te[zero_in_test].sum()),
        "recall_with": m["sensitivity"],
        "recall_without": m_no_zero["sensitivity"],
        "specificity_with": m["specificity"],
        "specificity_without": m_no_zero["specificity"],
        "delta_recall_pp": 100 * (m_no_zero["sensitivity"] - m["sensitivity"]),
        "delta_specificity_pp": 100 * (m_no_zero["specificity"] - m["specificity"]),
    }
    pd.DataFrame([zero_rec]).to_csv(
        OUTPUT_DIR / "p5_zero_respondent.csv", index=False, encoding="utf-8-sig"
    )

    print(pairs.round(4).to_string(index=False))
    print()
    print(json.dumps(mech, indent=2, ensure_ascii=False))
    print()
    print(json.dumps(zero_rec, indent=2, ensure_ascii=False))
    print(f"[done] -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
