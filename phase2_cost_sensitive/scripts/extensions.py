"""Phase 2 补做实验：召回 90/95/98% 目标、题量预算上限、标签口径敏感性。

三件事共用同一批轨迹：

1. 把停止扫描的题量预算从 20 题放宽到 40 题，检验“95% 召回下动态停止不可行”
   是不是预算上限造成的；
2. 在 98% 召回目标下比较动态停止与固定短表；
3. 在 R0 / R_inclusive / R_strict 三种标签口径下重跑同一套比较。

每个 (种子, 标签口径) 都重新划分、重新训练、重新在验证集选参数，测试集只报告。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2.baselines import fixed_lr_curve, l1_order, single_item_order  # noqa: E402
from p2.config import ANALYSIS_READY, OUTPUT_DIR, PHASE1_SRC, SPEC_FLOOR  # noqa: E402
from p2.evaluation import (  # noqa: E402
    apply_stop,
    dynamic_trajectory,
    fixed_trajectory,
    select_constrained,
    summarize,
    sweep_fixed_k,
    sweep_stop,
)
from p2.labels import compute_label_versions  # noqa: E402
from p2.partial_response_model import PartialResponseModel  # noqa: E402
from p2.question_selector import AssociationTables, ExpectedInfoGainSelector  # noqa: E402
from p2.stopping_policy import StoppingRule  # noqa: E402

sys.path.insert(0, str(PHASE1_SRC))

from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402

MAX_STEPS = 40
DEFAULT_SEEDS = (20261021, 1, 2)
VERSIONS = ("R0", "R_inclusive", "R_strict")
TARGETS = (0.90, 0.95, 0.98)
BUDGET_GRID_EXT = (6, 8, 10, 12, 15, 20, 30, 40)
K_GRID_EXT = (5, 8, 10, 15, 20, 30, 40)
THRS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def _cache_path(seed: int, version: str) -> Path:
    return Path(OUTPUT_DIR) / f"ext_cache_{seed}_{version}.npz"


def _build(seed: int, version: str, df, X, labels) -> dict:
    cache = _cache_path(seed, version)
    y = labels[version]
    names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
    tr, va, te = (np.where(names == s)[0] for s in ("train", "val", "test"))
    X_tr, y_tr = X[tr], y[tr]
    X_va, y_va = X[va], y[va]
    X_te, y_te = X[te], y[te]

    blob = {
        "y_va": y_va,
        "y_te": y_te,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_va": X_va,
        "X_te": X_te,
    }
    if cache.exists():
        z = np.load(cache)
        blob.update(
            PS_va=z["PS_va"],
            PS_te=z["PS_te"],
            FS_va=z["FS_va"],
            FS_te=z["FS_te"],
            order_l1=z["order_l1"].tolist(),
            order_auc=z["order_auc"].tolist(),
        )
        return blob

    model = PartialResponseModel(seed=seed).fit(X_tr, y_tr)
    tables = AssociationTables(X_tr)
    selector = ExpectedInfoGainSelector(tables)
    PS_va, _ = dynamic_trajectory(model, selector, X_va, MAX_STEPS)
    PS_te, _ = dynamic_trajectory(model, selector, X_te, MAX_STEPS)
    order_l1, _, _ = l1_order(X_tr, y_tr, X_va, y_va)
    order_auc = single_item_order(X_tr, y_tr)
    FS_va = fixed_trajectory(model, order_l1, X_va, MAX_STEPS)
    FS_te = fixed_trajectory(model, order_l1, X_te, MAX_STEPS)
    np.savez_compressed(
        cache,
        PS_va=PS_va,
        PS_te=PS_te,
        FS_va=FS_va,
        FS_te=FS_te,
        order_l1=np.asarray(order_l1, dtype=np.int64),
        order_auc=np.asarray(order_auc, dtype=np.int64),
    )
    blob.update(
        PS_va=PS_va,
        PS_te=PS_te,
        FS_va=FS_va,
        FS_te=FS_te,
        order_l1=list(order_l1),
        order_auc=order_auc,
    )
    return blob


def _lr_test_proba(blob: dict) -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {"auc": {}, "l1": {}}
    for name, order in (("auc", blob["order_auc"]), ("l1", blob["order_l1"])):
        for k in K_GRID_EXT:
            model = fit_fixed_lr(blob["X_tr"], blob["y_tr"], order, k, 0)
            out[name][k] = fixed_lr_proba(model, blob["X_te"], order, k)
    return out


def _evaluate(seed: int, version: str, blob: dict) -> list[dict]:
    y_va, y_te = blob["y_va"], blob["y_te"]
    PS_va, PS_te = blob["PS_va"], blob["PS_te"]
    FS_va, FS_te = blob["FS_va"], blob["FS_te"]
    n_te = len(y_te)

    rows = {
        "dyn_stop": sweep_stop(PS_va, y_va, MAX_STEPS, thrs=THRS, budgets=BUDGET_GRID_EXT),
        "fix_k": sweep_fixed_k(FS_va, y_va, K_GRID_EXT, thrs=THRS),
        "lr_k_l1": fixed_lr_curve(
            blob["X_tr"], blob["y_tr"], blob["X_va"], y_va,
            blob["order_l1"], K_GRID_EXT, thrs=THRS,
        ),
        "lr_k_auc": fixed_lr_curve(
            blob["X_tr"], blob["y_tr"], blob["X_va"], y_va,
            blob["order_auc"], K_GRID_EXT, thrs=THRS,
        ),
    }
    lr_te = _lr_test_proba(blob)

    out: list[dict] = []

    def emit(method: str, target: float, best, pred, cost):
        row = {
            "seed": seed,
            "label_version": version,
            "target": target,
            "method": method,
            "feasible": best is not None,
            "params": json.dumps(best) if best else "",
            "cost_mean": float(cost.mean()) if best else float("nan"),
            "recall": float("nan"),
            "specificity": float("nan"),
            "balanced_accuracy": float("nan"),
            "cost_items_median": float("nan"),
            "cost_items_p90": float("nan"),
            "n_test": int(n_te),
        }
        if best is not None:
            m = summarize(y_te, pred, cost)
            row.update(
                recall=m["sensitivity"],
                specificity=m["specificity"],
                balanced_accuracy=m["balanced_accuracy"],
                cost_items_median=m["cost_items_median"],
                cost_items_p90=m["cost_items_p90"],
            )
        out.append(row)

    for target in TARGETS:
        best = select_constrained(rows["dyn_stop"], target, SPEC_FLOOR)
        if best:
            rule = StoppingRule(
                "dynamic", int(best["max_items"]), hi=best["hi"], lo=best["lo"], thr=best["thr"]
            )
            cost, pred = apply_stop(PS_te, rule, thr=best["thr"])
            emit("D_dynamic_stop", target, best, pred, cost)
        else:
            emit("D_dynamic_stop", target, None, None, None)

        best = select_constrained(rows["fix_k"], target, SPEC_FLOOR)
        if best:
            k = int(best["k"])
            pred = (FS_te[:, k] >= best["thr"]).astype(int)
            emit("A_fixed_k_l1", target, best, pred, np.full(n_te, k))
        else:
            emit("A_fixed_k_l1", target, None, None, None)

        for key, name in (("lr_k_auc", "B1_fixed_lr"), ("lr_k_l1", "B2_fixed_lr_l1order")):
            best = select_constrained(rows[key], target, SPEC_FLOOR)
            if best:
                k = int(best["k"])
                p_te = lr_te["auc" if key == "lr_k_auc" else "l1"][k]
                pred = (p_te >= best["thr"]).astype(int)
                emit(name, target, best, pred, np.full(n_te, k))
            else:
                emit(name, target, None, None, None)

    return out


def run_seed(seed: int, versions=VERSIONS, df=None, X=None, labels=None) -> list[dict]:
    rows: list[dict] = []
    for version in versions:
        blob = _build(seed, version, df, X, labels)
        rows.extend(_evaluate(seed, version, blob))
        print(f"[seed {seed} {version}] done", flush=True)
    return rows


_DATA: tuple | None = None


def _init_worker() -> None:
    global _DATA
    df, X, _ = load_dataset(ANALYSIS_READY)
    _DATA = (df, X, compute_label_versions(X))


def _work(seed: int) -> list[dict]:
    df, X, labels = _DATA  # type: ignore[misc]
    return run_seed(seed, df=df, X=X, labels=labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for seed, part in zip(seeds, pool.map(_work, seeds)):
            rows.extend(part)
            print(f"[seed {seed}] {len(part)} rows ({time.time() - t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(Path(OUTPUT_DIR) / "extended_targets.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
