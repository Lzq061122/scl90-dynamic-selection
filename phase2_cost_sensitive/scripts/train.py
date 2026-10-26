"""Phase 2 训练入口：部分答卷条件模型 + 关联表 + 固定题序。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2.config import (  # noqa: E402
    ANALYSIS_READY,
    OUTPUT_DIR,
    PHASE1_SRC,
    SEED,
    ensure_dirs,
)
from p2.baselines import l1_order, single_item_order  # noqa: E402
from p2.partial_response_model import PartialResponseModel  # noqa: E402
from p2.question_selector import AssociationTables  # noqa: E402

sys.path.insert(0, str(PHASE1_SRC))

from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402


def _main_split(df, y, seed: int):
    names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=seed)
    return (
        np.where(names == "train")[0],
        np.where(names == "val")[0],
        np.where(names == "test")[0],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--data", default=str(ANALYSIS_READY))
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    args = ap.parse_args()

    ensure_dirs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df, X, labels = load_dataset(args.data)
    y = labels["y"]
    train_idx, val_idx, test_idx = _main_split(df, y, args.seed)
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    print(f"[data] n={len(df)} train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    model = PartialResponseModel(seed=args.seed)
    model.fit(X_tr, y_tr)
    print(f"[model] fitted in {time.time() - t0:.1f}s")

    tables = AssociationTables(X_tr)
    print("[tables] built")

    t1 = time.time()
    items_l1, best_c, val_bal_l1 = l1_order(X_tr, y_tr, X_val, y_val)
    print(f"[order] L1 C={best_c} val_bal={val_bal_l1:.4f} ({time.time() - t1:.1f}s)")

    items_auc = single_item_order(X_tr, y_tr)
    print(f"[order] single-item AUC top10={items_auc[:10]}")

    joblib.dump(
        {
            "model": model,
            "tables": tables,
            "order_l1": items_l1,
            "order_auc": items_auc,
            "l1_C": best_c,
            "l1_val_bal": val_bal_l1,
            "seed": args.seed,
        },
        out / "phase2_model.joblib",
        compress=3,
    )
    meta = {
        "seed": args.seed,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "l1_C": float(best_c),
        "l1_val_bal": float(val_bal_l1),
        "order_l1_top20": items_l1[:20],
        "order_auc_top20": items_auc[:20],
        "fit_seconds": round(time.time() - t0, 1),
    }
    (out / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] {out / 'phase2_model.joblib'}")


if __name__ == "__main__":
    main()
