"""P3：停止概率校准能否改善过早停止。

协议要求校准样本与拟合、评估隔离。这里采用三段隔离：

* **train**：Phase 2 已训练好的模型（本阶段不重训），只提供缓存的概率轨迹。
* **calib**：从验证集按 ``pattern_hash`` 再切一半，只用于拟合 Platt / Isotonic。
* **eval**：验证集另一半，用于选停止参数；test 完全不参与任何拟合或选参。

对照（uncalibrated）在同一个 eval 子集上选参，保证可比。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from p21.config import (  # noqa: E402
    BUDGET_GRID,
    HI_GRID,
    LO_GRID,
    OUTPUT_DIR,
    PHASE2_OUTPUT,
    RECALL_TARGETS,
    SEEDS,
    SPEC_FLOOR,
    THR_GRID,
    ensure_dirs,
)
from p21.policy_eval import evaluate_policy, select_constrained, sweep_policy  # noqa: E402

from p2.labels import compute_label_versions  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

MODES = ("S1", "S3")


def _half_split(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    half = set(uniq[: len(uniq) // 2].tolist())
    mask = np.array([g in half for g in groups])
    return np.where(mask)[0], np.where(~mask)[0]


def _fit(calib_ps: np.ndarray, y: np.ndarray, kind: str):
    n_steps = calib_ps.shape[1]
    p = calib_ps[:, :n_steps].ravel()
    yy = np.repeat(y, n_steps)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    if kind == "platt":
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(p.reshape(-1, 1), yy)
        return lambda x: lr.predict_proba(np.clip(x, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
    if kind == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p, yy)
        return lambda x: iso.predict(np.clip(x, 1e-6, 1 - 1e-6))
    raise ValueError(kind)


def _fmt(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    df, X, labels = load_dataset()
    labels = compute_label_versions(X)
    y0 = labels["R0"]
    groups = df["pattern_hash"].to_numpy()

    rows = []
    for seed in SEEDS:
        path = PHASE2_OUTPUT / f"rob_cache_{seed}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        names = stratified_group_split(y0, groups, seed=seed)
        va = np.where(names == "val")[0]
        te = np.where(names == "test")[0]
        g_va = groups[va]
        c_idx, e_idx = _half_split(g_va, seed + 7919)
        PS_va, PS_te = z["PS_va"], z["PS_te"]
        y_va, y_te = y0[va], y0[te]
        PS_c, PS_e = PS_va[c_idx], PS_va[e_idx]
        y_c, y_e = y_va[c_idx], y_va[e_idx]

        variants = {"uncalibrated": None}
        for kind in ("platt", "isotonic"):
            variants[kind] = _fit(PS_c, y_c, kind)

        for name, fn in variants.items():
            P_e = PS_e if fn is None else np.column_stack(
                [fn(PS_e[:, k]) for k in range(PS_e.shape[1])]
            )
            P_t = PS_te if fn is None else np.column_stack(
                [fn(PS_te[:, k]) for k in range(PS_te.shape[1])]
            )
            budgets = [b for b in BUDGET_GRID if b <= P_e.shape[1] - 1]
            for mode in MODES:
                grid = sweep_policy(P_e, y_e, mode, budgets, HI_GRID, LO_GRID, THR_GRID)
                for target in RECALL_TARGETS:
                    best = select_constrained(grid, target, SPEC_FLOOR)
                    rec = {
                        "seed": seed,
                        "calibration": name,
                        "mode": mode,
                        "target": target,
                        "feasible_val": best is not None,
                        "n_eval": len(y_e),
                    }
                    if best is None:
                        rows.append(rec)
                        continue
                    cfg = {
                        "mode": mode,
                        "max_items": int(best["max_items"]),
                        "hi": float(best["hi"]),
                        "lo": float(best["lo"]),
                        "thr": float(best["thr"]),
                    }
                    rec["cfg"] = json.dumps(cfg)
                    for k in ("cost_mean", "recall", "specificity", "balanced_accuracy"):
                        rec[f"val_{k}"] = best[k]
                    te_m = evaluate_policy(P_t, y_te, cfg)
                    for k, v in te_m.items():
                        rec[f"test_{k}"] = v
                    rec["meets_test"] = (
                        te_m["recall"] >= target - 1e-9
                        and te_m["specificity"] >= SPEC_FLOOR - 1e-9
                    )
                    rows.append(rec)
        print(f"[seed {seed}] done {time.time() - t0:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "p3_calibration.csv", index=False, encoding="utf-8-sig")
    print()
    print(
        out.groupby(["target", "mode", "calibration"])
        .agg(
            n=("seed", "size"),
            feas=("feasible_val", "mean"),
            val_cost=("val_cost_mean", "mean"),
            val_rec=("val_recall", "mean"),
            test_cost=("test_cost_mean", "mean"),
            test_rec=("test_recall", "mean"),
            test_spec=("test_specificity", "mean"),
            meets=("meets_test", "mean"),
        )
        .round(4)
        .to_string()
    )
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
