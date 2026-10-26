"""Phase 2 评估：成本—性能曲线、约束式比较、四组消融、强基线。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2.baselines import (  # noqa: E402
    bound_costs,
    evaluate_phase1_tree,
    fit_phase1_tree,
)
from p2.config import (  # noqa: E402
    K_GRID,
    OUTPUT_DIR,
    PHASE1_SRC,
    RECALL_TARGETS,
    SEED,
    SPEC_FLOOR,
)
from p2.evaluation import (  # noqa: E402
    apply_stop,
    dynamic_trajectory,
    fixed_trajectory,
    select_constrained,
    summarize,
    sweep_fixed_k,
    sweep_stop,
)
from p2.partial_response_model import PartialResponseModel  # noqa: E402
from p2.question_selector import AssociationTables, ExpectedInfoGainSelector  # noqa: E402
from p2.simulator import DynamicPolicy, run_episode  # noqa: E402
from p2.stopping_policy import StoppingRule  # noqa: E402

sys.path.insert(0, str(PHASE1_SRC))

from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba  # noqa: E402
from scl90ml.config import BALANCED_ORDER  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.metrics import binary_metrics  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

MAX_STEPS = 20
THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def replay_dynamic(model, selector, X, rule, limit=MAX_STEPS):
    policy = DynamicPolicy(model, selector, rule)
    preds, costs = [], []
    for i in range(len(X)):
        r = run_episode(policy, X[i], item_limit=limit)
        preds.append(r["prediction"])
        costs.append(r["cost"])
    return np.asarray(preds, dtype=int), np.asarray(costs, dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df, X, labels = load_dataset()
    y = labels["y"]
    names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=args.seed)
    tr, va, te = (np.where(names == s)[0] for s in ("train", "val", "test"))
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]
    print(f"[split] train={len(tr)} val={len(va)} test={len(te)}")

    blob = joblib.load(out / "phase2_model.joblib")
    model: PartialResponseModel = blob["model"]
    tables: AssociationTables = blob["tables"]
    order_l1 = blob["order_l1"]
    order_auc = blob["order_auc"]
    selector = ExpectedInfoGainSelector(tables)

    t = time.time()
    cache = out / f"traj_cache_{args.seed}.npz"
    if cache.exists():
        z = np.load(cache)
        PS_va, PS_te = z["PS_va"], z["PS_te"]
        print(f"[traj] cached {cache.name}")
    else:
        PS_va, _ = dynamic_trajectory(model, selector, X_va, MAX_STEPS)
        print(f"[traj] dynamic val {MAX_STEPS} steps {time.time() - t:.1f}s")
        t = time.time()
        PS_te, _ = dynamic_trajectory(model, selector, X_te, MAX_STEPS)
        print(f"[traj] dynamic test {MAX_STEPS} steps {time.time() - t:.1f}s")
        np.savez_compressed(cache, PS_va=PS_va, PS_te=PS_te)
    t = time.time()
    FS_va = fixed_trajectory(model, order_l1, X_va, MAX_STEPS)
    FS_te = fixed_trajectory(model, order_l1, X_te, MAX_STEPS)
    print(f"[traj] fixed val+test {time.time() - t:.1f}s")

    rows = {
        "dyn_stop": sweep_stop(PS_va, y_va, MAX_STEPS),
        "fix_stop": sweep_stop(FS_va, y_va, MAX_STEPS),
        "dyn_k": sweep_fixed_k(PS_va, y_va, K_GRID),
        "fix_k": sweep_fixed_k(FS_va, y_va, K_GRID),
    }

    lr_models = {k: fit_fixed_lr(X_tr, y_tr, order_auc, k, 0) for k in K_GRID}
    lr_rows = []
    for k in K_GRID:
        p_va = fixed_lr_proba(lr_models[k], X_va, order_auc, k)
        for thr in THRS:
            m = binary_metrics(y_va, (p_va >= thr).astype(int))
            lr_rows.append(
                {
                    "k": k,
                    "thr": thr,
                    "cost_mean": float(k),
                    "recall": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                }
            )
    rows["lr_k"] = lr_rows
    print(f"[sweep] {[(k, len(v)) for k, v in rows.items()]}")

    results = []

    def record(name, target, best, y_eval, pred, cost):
        results.append(
            {
                "method": name,
                "recall_target": target,
                "spec_floor": SPEC_FLOOR,
                "feasible": best is not None,
                "params": json.dumps(best, ensure_ascii=False) if best else "",
                **summarize(y_eval, pred, cost),
            }
        )

    def record_infeasible(name, target):
        results.append(
            {
                "method": name,
                "recall_target": target,
                "spec_floor": SPEC_FLOOR,
                "feasible": False,
                "params": "",
                "n": int(len(y_te)),
            }
        )

    selected_d_rule = None
    for target in RECALL_TARGETS:
        best = select_constrained(rows["dyn_stop"], target, SPEC_FLOOR)
        if best:
            rule = StoppingRule(
                "dynamic", int(best["max_items"]), hi=best["hi"], lo=best["lo"], thr=best["thr"]
            )
            cost, pred = apply_stop(PS_te, rule, thr=best["thr"])
            record("D_dynamic_stop", target, best, y_te, pred, cost)
            if target == 0.90:
                selected_d_rule = rule
        else:
            record_infeasible("D_dynamic_stop", target)

        best = select_constrained(rows["dyn_k"], target, SPEC_FLOOR)
        if best:
            rule = StoppingRule(
                "dynamic", int(best["k"]), hi=1.01, lo=-0.01, thr=best["thr"]
            )
            cost, pred = apply_stop(PS_te, rule, thr=best["thr"])
            record("C_dynamic_fixed_k", target, best, y_te, pred, cost)
        else:
            record_infeasible("C_dynamic_fixed_k", target)

        best = select_constrained(rows["fix_stop"], target, SPEC_FLOOR)
        if best:
            rule = StoppingRule(
                "dynamic", int(best["max_items"]), hi=best["hi"], lo=best["lo"], thr=best["thr"]
            )
            cost, _ = apply_stop(FS_te, rule)
            pred = (FS_te[np.arange(len(y_te)), cost] >= best["thr"]).astype(int)
            record("B_fixed_stop", target, best, y_te, pred, cost)
        else:
            record_infeasible("B_fixed_stop", target)

        best = select_constrained(rows["fix_k"], target, SPEC_FLOOR)
        if best:
            k = int(best["k"])
            pred = (FS_te[:, k] >= best["thr"]).astype(int)
            record("A_fixed_k_l1", target, best, y_te, pred, np.full(len(y_te), k))
        else:
            record_infeasible("A_fixed_k_l1", target)

        best = select_constrained(rows["lr_k"], target, SPEC_FLOOR)
        if best:
            k = int(best["k"])
            pred = (fixed_lr_proba(lr_models[k], X_te, order_auc, k) >= best["thr"]).astype(int)
            record("B1_fixed_lr", target, best, y_te, pred, np.full(len(y_te), k))
        else:
            record_infeasible("B1_fixed_lr", target)

    # 四组消融：在 10 题预算下区分“选题”与“停止”的独立作用
    K_ABL = 10

    def _best_thr(PS, yy, k):
        best = (-1.0, 0.5)
        for thr in THRS:
            m = binary_metrics(yy, (PS[:, k] >= thr).astype(int))
            if m["balanced_accuracy"] > best[0]:
                best = (m["balanced_accuracy"], thr)
        return best[1]

    thr_a = _best_thr(FS_va, y_va, K_ABL)
    record(
        "A_abl_fixed_k10", None, {"k": K_ABL, "thr": thr_a}, y_te,
        (FS_te[:, K_ABL] >= thr_a).astype(int), np.full(len(y_te), K_ABL),
    )
    thr_c = _best_thr(PS_va, y_va, K_ABL)
    record(
        "C_abl_dynamic_k10", None, {"k": K_ABL, "thr": thr_c}, y_te,
        (PS_te[:, K_ABL] >= thr_c).astype(int), np.full(len(y_te), K_ABL),
    )

    results.append(
        {
            "method": "A_full_90",
            "recall_target": None,
            "spec_floor": None,
            "feasible": True,
            "params": "",
            **summarize(y_te, y_te, np.full(len(y_te), 90)),
        }
    )

    tree = fit_phase1_tree(X_tr, y_tr, seed=args.seed)
    tree_row = evaluate_phase1_tree(tree, X_va, y_va, X_te, y_te)
    results.append(
        {
            "method": "P1_tree",
            "recall_target": None,
            "spec_floor": None,
            "feasible": True,
            "params": json.dumps({"max_depth": 10, "min_samples_leaf": 10}),
            **tree_row,
        }
    )

    for name, order in (
        ("P1_bound_fixed", list(range(1, 91))),
        ("P1_bound_balanced", BALANCED_ORDER),
    ):
        pred, cost, _ = bound_costs(X_te, order)
        results.append(
            {
                "method": name,
                "recall_target": None,
                "spec_floor": None,
                "feasible": True,
                "params": "",
                **summarize(y_te, pred, cost),
            }
        )

    res = pd.DataFrame(results)
    res.to_csv(out / "model_comparison.csv", index=False, encoding="utf-8-sig")

    abl_mask = res["method"].isin(
        ["A_abl_fixed_k10", "C_abl_dynamic_k10", "B_fixed_stop", "D_dynamic_stop"]
    ) & ((res["recall_target"] == 0.90) | res["recall_target"].isna())
    res[abl_mask].to_csv(out / "ablation.csv", index=False, encoding="utf-8-sig")

    if selected_d_rule is not None:
        policy = DynamicPolicy(model, selector, selected_d_rule)
        rows_path = []
        for i in range(min(20, len(X_te))):
            r = run_episode(policy, X_te[i], item_limit=MAX_STEPS)
            rows_path.append(
                {
                    "sample_id": f"test-{i}",
                    "true_label": int(y_te[i]),
                    "prediction": r["prediction"],
                    "probability": round(float(r["probability"]), 4),
                    "cost": r["cost"],
                    "stop_reason": r["stop_reason"],
                    "items": " ".join(str(x) for x in r["items"]),
                    "answers": " ".join(str(x) for x in r["answers"]),
                }
            )
        pd.DataFrame(rows_path).to_csv(
            out / "paths.csv", index=False, encoding="utf-8-sig"
        )

    # 一致性抽查：离线轨迹 + apply_stop 必须与逐步真实回放逐条一致
    check_rule = StoppingRule("dynamic", 10, hi=0.90, lo=0.15, thr=0.5)
    c_cost, c_pred = apply_stop(PS_te, check_rule, thr=0.5)
    r_pred, r_cost = replay_dynamic(model, selector, X_te[:150], check_rule)
    agree = bool((c_pred[:150] == r_pred).all() and (c_cost[:150] == r_cost).all())
    print(f"[check] trajectory vs replay agree={agree}")
    if not agree:
        raise SystemExit("trajectory/replay mismatch")

    curves = []
    for key, rs in rows.items():
        for r in rs:
            curves.append(
                {
                    "scheme": key,
                    "cost": float(r.get("k", r.get("max_items"))),
                    "recall": r["recall"],
                    "specificity": r["specificity"],
                    "balanced_accuracy": r["balanced_accuracy"],
                    "hi": r.get("hi"),
                    "lo": r.get("lo"),
                    "thr": r.get("thr"),
                }
            )
    pd.DataFrame(curves).to_csv(out / "cost_performance.csv", index=False, encoding="utf-8-sig")

    cols = ["method", "recall_target", "cost_mean", "sensitivity", "specificity", "balanced_accuracy"]
    print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[done] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
