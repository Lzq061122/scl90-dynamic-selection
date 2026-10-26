"""误判分析：动态停止方案在测试集上的 FN/FP 结构。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "src"))

from p2.config import ANALYSIS_READY, OUTPUT_DIR, SEED  # noqa: E402
from p2.evaluation import apply_stop  # noqa: E402
from p2.stopping_policy import StoppingRule  # noqa: E402
from scl90ml.data import load_dataset  # noqa: E402
from scl90ml.splits import stratified_group_split  # noqa: E402


def main() -> None:
    df, X, labels = load_dataset(ANALYSIS_READY)
    y = labels["y"]
    names = stratified_group_split(y, df["pattern_hash"].to_numpy(), seed=SEED)
    te = np.where(names == "test")[0]

    comp = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    row = comp[(comp["method"] == "D_dynamic_stop") & (comp["recall_target"] == 0.90)].iloc[0]
    p = json.loads(row["params"])
    rule = StoppingRule("dynamic", int(p["max_items"]), hi=p["hi"], lo=p["lo"], thr=p["thr"])

    z = np.load(OUTPUT_DIR / f"traj_cache_{SEED}.npz")
    PS_te = z["PS_te"]
    cost, pred = apply_stop(PS_te, rule, thr=p["thr"])

    sub = df.iloc[te].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "record_id": sub["record_id"],
            "y_true": y[te],
            "y_pred": pred,
            "proba": PS_te[np.arange(len(te)), cost],
            "cost": cost,
            "total": sub["r0_total"],
            "pst": sub["r0_pst"],
            "max_factor_mean": sub["r0_max_factor_mean"],
        }
    )
    out.to_csv(OUTPUT_DIR / "errors_phase2.csv", index=False, encoding="utf-8-sig")

    fn = out[(out.y_true == 1) & (out.y_pred == 0)]
    fp = out[(out.y_true == 0) & (out.y_pred == 1)]
    for name, d in (("FN", fn), ("FP", fp)):
        if len(d) == 0:
            continue
        single = int(
            (
                (d["total"] >= 70).astype(int)
                + (d["pst"] > 43).astype(int)
                + (d["max_factor_mean"] >= 1.0).astype(int)
                == 1
            ).sum()
        )
        print(
            f"{name} n={len(d)} cost_mean={d['cost'].mean():.2f} "
            f"total={d['total'].mean():.1f} pst={d['pst'].mean():.1f} "
            f"maxf={d['max_factor_mean'].mean():.2f} single_component={single}"
        )

    summary = {
        "n_test": int(len(te)),
        "fn": int(len(fn)),
        "fp": int(len(fp)),
        "fn_cost_mean": float(fn["cost"].mean()) if len(fn) else None,
        "fp_cost_mean": float(fp["cost"].mean()) if len(fp) else None,
    }
    (OUTPUT_DIR / "error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
