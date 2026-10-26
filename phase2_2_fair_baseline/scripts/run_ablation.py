"""P3：隔离 28.33 题的来源。

A0 完全复刻旧协议（跨种子题序 + val 拟合 + val 内 OOF 选参），必须与
phase2_1_stop_audit/outputs/p4_fair_fixed.csv 对上；其余变体每次只改一个因素。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

P22_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P22_ROOT / "src"))

from p22.config import (  # noqa: E402
    CACHE_DIR,
    DATA_PATH,
    K_GRID,
    LEGACY_OUTPUT,
    OUTPUT_DIR,
    SEEDS,
    SPEC_FLOOR,
    TARGETS,
    THR_GRID,
)
from p22.evaluate import (  # noqa: E402
    fixed_cols,
    fit_final_fixed,
    select_constrained,
    sweep_fixed_lr,
)
from p22.protocol import outer_split  # noqa: E402
from scl90ml.baselines import fit_fixed_lr, fixed_lr_proba  # noqa: E402
from scl90ml.metrics import binary_metrics  # noqa: E402

LEGACY_K_GRID = (5, 8, 10, 15, 20, 30, 40)
N_FOLDS = 5

VARIANTS = (
    ("A0", "legacy", "val", "oof", LEGACY_K_GRID),
    ("A1", "legacy", "train", "oof", LEGACY_K_GRID),
    ("A2", "own", "val", "oof", LEGACY_K_GRID),
    ("A3", "own", "train", "oof", LEGACY_K_GRID),
    ("A4b", "own", "train", "direct", LEGACY_K_GRID),
    ("A4", "own", "train", "direct", K_GRID),
    ("A5", "l1", "train", "direct", K_GRID),
    ("A6", "greedy", "train", "direct", K_GRID),
)

FIELDS = [
    "variant", "seed", "target", "feasible_val", "k", "thr",
    "val_recall", "val_specificity", "test_cost_mean",
    "test_recall", "test_specificity", "test_balanced_accuracy",
    "meets_test",
]


def _folds_legacy(groups: np.ndarray, seed: int, k: int) -> list[np.ndarray]:
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    assign = {g: i % k for i, g in enumerate(uniq)}
    fold_id = np.array([assign[g] for g in groups])
    return [np.where(fold_id == f)[0] for f in range(k)]


def _oof_grid(sp, order: list[int], seed: int, k_grid) -> list[dict]:
    folds = _folds_legacy(sp.groups[sp.va], seed + 104729, N_FOLDS)
    Xva, yva = sp.X_va, sp.y_va
    oof = {k: np.zeros(len(sp.va)) for k in k_grid}
    for k in k_grid:
        for f in range(N_FOLDS):
            hold = folds[f]
            rest = np.concatenate([folds[g] for g in range(N_FOLDS) if g != f])
            model = fit_fixed_lr(Xva[rest], yva[rest], order, k, 0)
            oof[k][hold] = fixed_lr_proba(model, Xva[hold], order, k)

    rows = []
    for k in k_grid:
        for thr in THR_GRID:
            m = binary_metrics(yva, (oof[k] >= thr).astype(int))
            rows.append(
                {
                    "k": k,
                    "thr": float(thr),
                    "cost_mean": float(k),
                    "recall": m["sensitivity"],
                    "specificity": m["specificity"],
                    "balanced_accuracy": m["balanced_accuracy"],
                }
            )
    return rows


def _eval_variant(sp, order, seed, fit_on, select_mode, k_grid, target):
    if select_mode == "oof":
        grid = _oof_grid(sp, order, seed, k_grid)
    else:
        grid = sweep_fixed_lr(sp, order, seed, ks=k_grid)

    best = select_constrained(grid, target, SPEC_FLOOR)
    if best is None:
        return {"feasible_val": False}

    k = int(best["k"])
    thr = float(best["thr"])
    if fit_on == "val":
        model = fit_fixed_lr(sp.X_va, sp.y_va, order, k, 0)
        proba = fixed_lr_proba(model, sp.X_te, order, k)
    else:
        model = fit_final_fixed(sp, order, k, seed)
        cols = fixed_cols(order, k)
        proba = model.predict_proba(sp.X_te[:, cols])[:, 1]

    m = binary_metrics(sp.y_te, (proba >= thr).astype(int))
    return {
        "feasible_val": True,
        "k": k,
        "thr": thr,
        "val_recall": float(best["recall"]),
        "val_specificity": float(best["specificity"]),
        "test_cost_mean": float(k),
        "test_recall": m["sensitivity"],
        "test_specificity": m["specificity"],
        "test_balanced_accuracy": m["balanced_accuracy"],
        "meets_test": bool(
            m["sensitivity"] >= target - 1e-9 and m["specificity"] >= SPEC_FLOOR - 1e-9
        ),
    }


def _check_a0_matches_legacy(rows: list[dict]) -> None:
    import pandas as pd

    ref_path = LEGACY_OUTPUT / "p4_fair_fixed.csv"
    if not ref_path.exists():
        print("[warn] 找不到 p4_fair_fixed.csv，跳过 A0 复刻校验", flush=True)
        return
    ref = pd.read_csv(ref_path)
    ref = ref[ref["target"].isin(TARGETS)]
    got = pd.DataFrame([r for r in rows if r["variant"] == "A0" and r["feasible_val"]])
    merged = ref.merge(got, on=["seed", "target"], suffixes=("_ref", "_new"))
    if merged.empty:
        print("[warn] A0 与旧结果没有可比行", flush=True)
        return
    for col in ("k", "thr", "test_recall", "test_specificity"):
        if col in merged:
            diff = (merged[f"{col}_ref"] - merged[f"{col}_new"]).abs().max()
            print(f"[A0 check] max |{col}| diff = {diff:.3e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--out", default=str(OUTPUT_DIR / "p3_ablation.csv"))
    args = ap.parse_args()

    from scl90ml.data import compute_r0_labels, load_dataset, pattern_hash

    seeds = list(SEEDS) if args.seeds == "all" else [int(x) for x in args.seeds.split(",")]
    _, X, _ = load_dataset(DATA_PATH)
    y = compute_r0_labels(X)["y"]
    groups = pattern_hash(X)

    legacy_order = [int(v) for v in np.load(LEGACY_OUTPUT.parent.parent / "phase2_cost_sensitive" / "outputs" / "ext_cache_20261021_R0.npz")["order_auc"]]

    rows: list[dict] = []
    for seed in seeds:
        sp = outer_split(X, y, groups, seed)
        with np.load(CACHE_DIR / f"seed_{seed}.npz") as z:
            own = {name: z[f"order_{name}"].tolist() for name in ("auc", "l1", "greedy")}
        order_map = {"legacy": legacy_order, "own": own["auc"], "l1": own["l1"], "greedy": own["greedy"]}

        for name, order_key, fit_on, select_mode, k_grid in VARIANTS:
            for target in TARGETS:
                out = _eval_variant(sp, order_map[order_key], seed, fit_on, select_mode, k_grid, target)
                rows.append({"variant": name, "seed": seed, "target": target, **out})
        print(f"[seed {seed}] ablation done", flush=True)

    _check_a0_matches_legacy(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
