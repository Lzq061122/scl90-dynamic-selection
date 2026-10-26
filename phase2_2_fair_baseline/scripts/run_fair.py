"""主实验：B1/B2/G（固定 LR）、F_*（固定题序+遮蔽）、D0（动态选题+固定 K）、D（动态+早停）。

每个种子共享同一 train/val/test 划分；val 选参，test 只评估一次。
输出 outputs/fair_runs.csv。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

P22_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P22_ROOT / "src"))

from p22.config import CACHE_DIR, DATA_PATH, OUTPUT_DIR, SEEDS, SPEC_FLOOR, TARGETS  # noqa: E402
from p22.evaluate import (  # noqa: E402
    eval_dynamic_on_test,
    eval_fixed_on_test,
    eval_fixed_trajectory_on_test,
    select_constrained,
    sweep_dynamic,
    sweep_fixed_lr,
    sweep_fixed_trajectory,
)
from p22.protocol import outer_split  # noqa: E402

ORDER_OF = {"B1": "auc", "B2": "l1", "G": "greedy", "F_auc": "auc", "F_l1": "l1", "F_greedy": "greedy"}
METHODS = ("B1", "B2", "G", "F_auc", "F_l1", "F_greedy", "D0", "D")

FIELDS = [
    "seed", "target", "method", "status", "order_name",
    "k", "thr", "hi", "lo", "max_items",
    "val_cost_mean", "val_recall", "val_specificity",
    "test_cost_mean", "test_cost_median", "test_cost_p90",
    "test_recall", "test_specificity", "test_balanced_accuracy",
    "tp", "fp", "tn", "fn",
    "meets_recall", "meets_spec",
]


def _load_cache(seed: int) -> dict:
    import numpy as np

    path = CACHE_DIR / f"seed_{seed}.npz"
    if not path.exists():
        raise FileNotFoundError(f"缺少轨迹缓存 {path}，先运行 build_trajectories.py")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _val_rows(sp, cache: dict, seed: int) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    for method in ("B1", "B2", "G"):
        order = cache[f"order_{ORDER_OF[method]}"].tolist()
        rows[method] = sweep_fixed_lr(sp, order, seed)
    for method in ("F_auc", "F_l1", "F_greedy"):
        name = ORDER_OF[method]
        rows[method] = sweep_fixed_trajectory(cache[f"FS_{name}_va"].astype(float), sp.y_va)
    rows["D0"] = sweep_fixed_trajectory(cache["PS_va"].astype(float), sp.y_va)
    rows["D"] = sweep_dynamic(cache["PS_va"].astype(float), sp.y_va, mode="S3")
    return rows


def _test_row(sp, cache: dict, seed: int, method: str, cfg: dict) -> dict:
    if method in ("B1", "B2", "G"):
        order = cache[f"order_{ORDER_OF[method]}"].tolist()
        return eval_fixed_on_test(sp, order, int(cfg["k"]), float(cfg["thr"]), seed)
    if method.startswith("F_"):
        name = ORDER_OF[method]
        return eval_fixed_trajectory_on_test(
            cache[f"FS_{name}_te"].astype(float), sp.y_te, int(cfg["k"]), float(cfg["thr"])
        )
    if method == "D0":
        return eval_fixed_trajectory_on_test(
            cache["PS_te"].astype(float), sp.y_te, int(cfg["k"]), float(cfg["thr"])
        )
    if method == "D":
        return eval_dynamic_on_test(cache["PS_te"].astype(float), sp.y_te, cfg)
    raise ValueError(method)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "fair_runs.csv"))
    args = ap.parse_args()

    from scl90ml.data import compute_r0_labels, load_dataset, pattern_hash

    seeds = list(SEEDS) if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]
    _, X, _ = load_dataset(DATA_PATH)
    y = compute_r0_labels(X)["y"]
    groups = pattern_hash(X)

    out_rows = []
    for seed in seeds:
        sp = outer_split(X, y, groups, seed)
        cache = _load_cache(seed)
        if not (np_equal(cache["va_index"], sp.va) and np_equal(cache["te_index"], sp.te)):
            raise RuntimeError(f"seed {seed} 的缓存划分与当前划分不一致")
        val_rows = _val_rows(sp, cache, seed)

        for target in TARGETS:
            for method in METHODS:
                best = select_constrained(val_rows[method], target, SPEC_FLOOR)
                base = {
                    "seed": seed,
                    "target": target,
                    "method": method,
                    "order_name": ORDER_OF.get(method, "dynamic"),
                }
                if best is None:
                    base.update({"status": "val_infeasible"})
                    out_rows.append(base)
                    continue
                test = _test_row(sp, cache, seed, method, best)
                status = (
                    "test_meets"
                    if test["recall"] >= target and test["specificity"] >= SPEC_FLOOR
                    else "test_below_target"
                )
                base.update(
                    {
                        "status": status,
                        "k": int(best.get("k", best.get("max_items"))),
                        "thr": float(best["thr"]),
                        "hi": float(best.get("hi", float("nan"))),
                        "lo": float(best.get("lo", float("nan"))),
                        "max_items": int(best.get("max_items", best.get("k"))),
                        "val_cost_mean": float(best["cost_mean"]),
                        "val_recall": float(best["recall"]),
                        "val_specificity": float(best["specificity"]),
                        "test_cost_mean": test["cost_mean"],
                        "test_cost_median": test["cost_median"],
                        "test_cost_p90": test["cost_p90"],
                        "test_recall": test["recall"],
                        "test_specificity": test["specificity"],
                        "test_balanced_accuracy": test["balanced_accuracy"],
                        "tp": test["tp"],
                        "fp": test["fp"],
                        "tn": test["tn"],
                        "fn": test["fn"],
                        "meets_recall": bool(test["recall"] >= target),
                        "meets_spec": bool(test["specificity"] >= SPEC_FLOOR),
                    }
                )
                out_rows.append(base)
        print(f"[seed {seed}] done, rows={len(out_rows)}", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {args.out} rows={len(out_rows)}")


def np_equal(a, b) -> bool:
    import numpy as np

    return a.shape == b.shape and bool(np.array_equal(a, b))


if __name__ == "__main__":
    main()
